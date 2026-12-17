"""Start the coordinator and every worker in a config as separate processes.

    python -m relaylm.launch --config configs/local.toml               # run until Ctrl-C
    python -m relaylm.launch --config configs/local.toml --duration 10 --check
    python -m relaylm.launch --config configs/local.toml --restart     # supervise workers

Each process logs to <log-dir>/<name>.log. The cluster is ready once every worker has
registered and the coordinator has configured the pipeline (epoch >= 1); the timed run
starts then. With --check, the exit code is 0 only if every worker is still alive when
the run ends.

With --restart, a worker that exits (killed, crashed, or fenced by the coordinator) is
started again; it registers as a new incarnation and becomes a spare (strategy B restores
its checkpoints, strategy C makes it the new standby). With a write-ahead log (--wal or
[coordinator] wal) the coordinator is restarted too and carries on from the log. Process
ids are kept in <log-dir>/pids.json for the fault tools (python -m relaylm.faults).

A config with a [proxy] section also starts the delay/drop proxy (relaylm/proxy.py);
its per-method counts go to <log-dir>/proxy_stats.json.

GPU assignment: a worker's `gpu` is an index into the GPUs this launcher can see. If
CUDA_VISIBLE_DEVICES is already set (SLURM does this), the index picks from that list.

Several machines: give every process its host in the config and run the launcher on
each machine with --local-only; it starts only the processes whose host is this machine
(only_hosts in code). See relaylm/twonode.py.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import grpc

from relaylm import config as cfg
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc


def gpu_env(worker: cfg.WorkerConfig, base: dict[str, str]) -> dict[str, str]:
    env = dict(base)
    if worker.gpu is None:
        env["CUDA_VISIBLE_DEVICES"] = ""
        return env
    visible = base.get("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = [x for x in visible.split(",") if x]
        if worker.gpu >= len(ids):
            raise cfg.ConfigError(f"{worker.id}: gpu {worker.gpu} but only {len(ids)} visible "
                                  f"(CUDA_VISIBLE_DEVICES={visible})")
        env["CUDA_VISIBLE_DEVICES"] = ids[worker.gpu]
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(worker.gpu)
    return env


def local_names() -> set[str]:
    """Names a config may use for this machine (the configs use hostnames)."""
    name = socket.gethostname()
    return {"localhost", "127.0.0.1", "::1", name, name.split(".")[0], socket.getfqdn()}


def query_status(address: str, timeout_s: float = 5.0) -> pb.StatusReply:
    deadline = time.monotonic() + timeout_s
    with grpc.insecure_channel(address) as channel:
        stub = pb_grpc.CoordinatorStub(channel)
        while True:
            try:
                return stub.Status(pb.StatusRequest(), timeout=1.0)
            except grpc.RpcError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.2)


def standby_ready(status: pb.StatusReply, config: cfg.ClusterConfig) -> bool:
    """Strategy C only: a standby is armed and, if standbys preload, holds every layer.

    A worker armed as the new standby after a promotion loads all layers in the
    background (seconds); promoting it before that waits for the load to finish.
    """
    if config.recovery.strategy != "C":
        return True
    if not status.standby:
        return False
    if not config.recovery.standby_preload:
        return True
    return any(w.worker_id == status.standby and w.stats.get("preloaded", 0) >= 1
               for w in status.workers)


def print_status(status: pb.StatusReply, config: cfg.ClusterConfig) -> bool:
    seen = {w.worker_id: w for w in status.workers}
    print(f"\nepoch {status.epoch}" + (f", pipeline {' -> '.join(status.pipeline)}"
                                       if status.pipeline else ""))
    print(f"{'worker':<10} {'role':<8} {'state':<8} {'beats':>6} {'lease ms':>9}  gpu")
    ok = True
    for spec in config.workers:
        w = seen.get(spec.id)
        if w is None:
            print(f"{spec.id:<10} {spec.role:<8} {'missing':<8}")
            ok = False
            continue
        print(f"{w.worker_id:<10} {w.role:<8} {w.state:<8} {w.heartbeats:>6} "
              f"{w.lease_remaining_ms:>9}  {w.gpu_name}")
        ok &= w.state == "alive" and w.heartbeats > 0
    return ok


class Cluster:
    """Coordinator + workers as child processes. Usable as a context manager.

    With restart=True a supervisor thread starts any worker that exits again (never the
    coordinator), so a killed or fenced worker comes back as a spare.
    """

    def __init__(self, config_path: str | Path, log_dir: str | Path | None = None,
                 microbatches: int | None = None, quiet: bool = False,
                 restart: bool = False, restart_delay_s: float = 0.5,
                 strategy: str | None = None, checkpoint_interval: int | None = None,
                 wal: str | None = None, only_hosts=None):
        self.config_path = str(Path(config_path).resolve())
        self.config = cfg.with_overrides(cfg.load(self.config_path), microbatches,
                                         strategy, checkpoint_interval)
        self.microbatches = microbatches
        self.strategy = strategy
        self.checkpoint_interval = checkpoint_interval
        self.wal = wal if wal is not None else self.config.coordinator.wal
        self.log_dir = Path(log_dir or f"logs/{datetime.now():%Y%m%d-%H%M%S}")
        # Start only the processes placed on these hosts (the rest run under another
        # launcher on another machine); None = all of them.
        self.only_hosts = set(only_hosts) if only_hosts is not None else None
        self.quiet = quiet
        self.restart = restart
        self.restart_delay_s = restart_delay_s
        self.procs: dict[str, subprocess.Popen] = {}
        self.restarts: list[tuple[str, int]] = []      # (worker, exit code), in order
        self._commands: dict[str, tuple[list[str], dict[str, str]]] = {}
        self._logs = []
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._supervisor: threading.Thread | None = None

    @property
    def address(self) -> str:
        return self.config.coordinator.address

    def start(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        coord = [sys.executable, "-m", "relaylm.coordinator.server", "--config", self.config_path]
        if self.microbatches is not None:
            coord += ["--microbatches", str(self.microbatches)]
        if self.strategy is not None:
            coord += ["--strategy", self.strategy]
        if self.checkpoint_interval is not None:
            coord += ["--checkpoint-interval", str(self.checkpoint_interval)]
        if self.wal:
            coord += ["--wal", str(self.wal)]
        commands = []
        here = lambda host: self.only_hosts is None or host in self.only_hosts  # noqa: E731
        with_coordinator = here(self.config.coordinator.host)
        if self.config.proxy.targets and with_coordinator:
            commands.append(("proxy", [sys.executable, "-m", "relaylm.proxy", "--config",
                                       self.config_path, "--stats",
                                       str(self.log_dir / "proxy_stats.json")],
                             dict(os.environ, CUDA_VISIBLE_DEVICES="")))
        if with_coordinator:
            commands.append(("coordinator", coord, dict(os.environ)))
        for w in self.config.workers:
            if not here(w.host):
                continue
            commands.append((w.id, [sys.executable, "-m", "relaylm.stage.server",
                                    "--config", self.config_path, "--worker", w.id],
                             gpu_env(w, os.environ)))
        if not self.quiet:
            print(f"logs in {self.log_dir}/")
        for name, cmd, env in commands:
            self._commands[name] = (cmd, env)
            self._spawn(name, mode="w")
            if not self.quiet:
                gpu = env.get("CUDA_VISIBLE_DEVICES", "-") if name != "coordinator" else "-"
                print(f"started {name:<12} pid {self.procs[name].pid:<8} "
                      f"CUDA_VISIBLE_DEVICES={gpu}")
        if self.restart:
            self._supervisor = threading.Thread(target=self._supervise, name="supervisor",
                                                daemon=True)
            self._supervisor.start()

    def _spawn(self, name: str, mode: str) -> None:
        cmd, env = self._commands[name]
        log_file = open(self.log_dir / f"{name}.log", mode)
        self._logs.append(log_file)
        with self._lock:
            self.procs[name] = subprocess.Popen(cmd, env=env, stdout=log_file,
                                                stderr=subprocess.STDOUT)
            self._write_pids()

    def _write_pids(self) -> None:
        pids = {n: p.pid for n, p in self.procs.items()}
        (self.log_dir / "pids.json").write_text(json.dumps(pids, indent=1) + "\n")

    def _supervise(self) -> None:
        while not self._stopping.wait(0.2):
            for name, proc in list(self.procs.items()):
                if proc.poll() is None or name == "proxy" \
                        or (name == "coordinator" and not self.wal):
                    continue
                if self._stopping.wait(self.restart_delay_s):
                    return
                self.restarts.append((name, proc.returncode))
                if not self.quiet:
                    print(f"{name} exited with code {proc.returncode}; restarting")
                self._spawn(name, mode="a")

    def pid(self, name: str) -> int:
        with self._lock:
            return self.procs[name].pid

    def signal(self, name: str, sig: int) -> int:
        """Send a signal to one process; returns its pid."""
        pid = self.pid(name)
        os.kill(pid, sig)
        return pid

    def exited(self) -> list[str]:
        return [n for n, p in self.procs.items() if p.poll() is not None]

    def _crashed(self, restarts_before: int) -> list[str]:
        """Processes that crashed since restarts_before. With the supervisor running, a
        worker that exits because it was declared failed (heartbeats lost while starting,
        say) is restarted like after any false suspicion, so it doesn't count."""
        supervised = self._supervisor is not None
        fenced = lambda code: supervised and code == cfg.EXIT_FENCED  # noqa: E731
        names = {n for n, p in self.procs.items()
                 if p.poll() is not None and not fenced(p.returncode)}
        names |= {n for n, code in self.restarts[restarts_before:] if not fenced(code)}
        return sorted(names)

    def is_ready(self) -> bool:
        try:
            status = query_status(self.address, timeout_s=0.5)
        except grpc.RpcError:
            return False
        alive = {w.worker_id for w in status.workers if w.state == "alive"}
        if status.epoch < 1 or not all(w.id in alive for w in self.config.workers):
            return False
        # Strategy C: wait until the standby is armed, so runs start in a steady state.
        return standby_ready(status, self.config)

    def wait_ready(self, timeout_s: float = 300, stop=lambda: False) -> tuple[bool, list[str]]:
        """Returns (ready, crashed process names)."""
        start, restarts = time.monotonic(), len(self.restarts)
        while not stop() and time.monotonic() - start < timeout_s:
            crashed = self._crashed(restarts)
            if crashed:
                return False, crashed
            if self.is_ready():
                if not self.quiet:
                    print(f"pipeline ready after {time.monotonic() - start:.1f}s")
                return True, []
            time.sleep(0.5)
        return False, []

    def stop(self) -> None:
        self._stopping.set()
        if self._supervisor is not None:
            self._supervisor.join(timeout=5)
        for p in self.procs.values():
            if p.poll() is None:
                try:
                    os.kill(p.pid, signal.SIGCONT)   # a paused process can't handle SIGTERM
                    p.terminate()
                except ProcessLookupError:
                    pass
        for p in self.procs.values():
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        for f in self._logs:
            f.close()

    def __enter__(self) -> "Cluster":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--duration", type=float, default=0,
                        help="seconds to run once the pipeline is ready; 0 = until Ctrl-C")
    parser.add_argument("--startup-timeout", type=float, default=300,
                        help="seconds to wait for the pipeline to become ready")
    parser.add_argument("--microbatches", type=int, default=None)
    parser.add_argument("--check", action="store_true",
                        help="exit non-zero unless every worker is alive at the end")
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--restart", action="store_true",
                        help="restart workers that exit (they rejoin as spares)")
    parser.add_argument("--strategy", choices=cfg.STRATEGIES, default=None,
                        help="override [recovery] strategy")
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--wal", default=None, help="coordinator write-ahead log path")
    parser.add_argument("--local-only", action="store_true",
                        help="start only the processes whose host is this machine")
    args = parser.parse_args(argv)

    cluster = Cluster(args.config, args.log_dir, args.microbatches, restart=args.restart,
                      strategy=args.strategy, checkpoint_interval=args.checkpoint_interval,
                      wal=args.wal, only_hosts=local_names() if args.local_only else None)
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    ok = False
    try:
        cluster.start()
        ready, crashed = cluster.wait_ready(args.startup_timeout, stop=lambda: stop)
        if ready:
            deadline = time.monotonic() + args.duration if args.duration else None
            while not stop and (deadline is None or time.monotonic() < deadline):
                if not args.restart:
                    crashed = cluster.exited()
                else:      # the supervisor restarts workers (and a coordinator with a log)
                    crashed = [n for n in cluster.exited()
                               if n == "proxy" or (n == "coordinator" and not cluster.wal)]
                if crashed:
                    break
                time.sleep(0.2)
        elif not crashed and not stop:
            print(f"pipeline not ready within {args.startup_timeout:.0f}s")
        for name in crashed:
            print(f"{name} exited early with code {cluster.procs[name].returncode}; "
                  f"see {cluster.log_dir / (name + '.log')}")
        ok = ready and not crashed
        if "coordinator" not in cluster.exited():
            try:
                ok &= print_status(query_status(cluster.address), cluster.config)
            except grpc.RpcError as e:
                print(f"could not reach coordinator: {e.code().name}")
                ok = False
        else:
            ok = False
    finally:
        cluster.stop()

    if args.check:
        print("\ncluster check:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
