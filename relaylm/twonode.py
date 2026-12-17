"""One RelayLM cluster across two machines (on Ada: two SLURM jobs on different nodes).

The head machine runs the coordinator, its share of the workers and the experiment; the
tail machine runs an agent that starts and stops its share of each cluster when the head
asks. The config names every process's host, and each side starts only its own
(Cluster(only_hosts=...)).

They meet through a directory both can read (home is NFS on Ada): the agent writes
<dir>/tail.json (host, port, a secret key; readable only by the user) and listens; the
head reads it and connects. Commands then go over that connection, authenticated with
the key (multiprocessing.connection), not through files: NFS can take tens of seconds
to show one node a file another node just wrote.

    python -m relaylm.twonode agent --dir logs/twonode/<tag>        # on the tail machine

The head pings every few seconds; an agent that hears nothing for a minute, or whose
connection drops, stops its processes and exits.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal as signals
import socket
import statistics
import subprocess
import sys
import threading
import time
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener
from pathlib import Path

from relaylm.launch import Cluster, local_names

TAIL_FILE = "tail.json"
IDLE_LIMIT_S = 60.0          # agent: quit if the head says nothing for this long
PING_EVERY_S = 10.0          # head: keep-alive interval


def short_host() -> str:
    return socket.gethostname().split(".")[0]


def gpu_names() -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def write_private(path: Path, data: dict) -> None:
    """Atomically write JSON readable only by this user (it holds the key)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


# ---------------------------------------------------------------------- tail side

class Agent:
    def __init__(self, directory: Path, profile_cmd: list[str] | None = None):
        self.dir = directory
        self.cluster: Cluster | None = None
        self.profile_cmd = profile_cmd

    def handle(self, msg: dict) -> dict:
        op = msg.get("op")
        if op == "ping":
            return {"ok": True}
        if op == "start":
            self.stop()
            os.environ.update(msg.get("env", {}))   # children inherit (RELAYLM_PORT_BASE)
            hosts = msg.get("hosts") or local_names()
            self.cluster = Cluster(msg["config"], log_dir=msg["log_dir"], quiet=True,
                                   restart=msg.get("restart", False),
                                   strategy=msg.get("strategy"),
                                   checkpoint_interval=msg.get("interval"), only_hosts=hosts)
            self.cluster.start()
            return {"ok": True, "started": sorted(self.cluster.procs)}
        if op == "stop":
            self.stop()
            return {"ok": True}
        if op == "signal":
            if self.cluster is None:
                return {"ok": False, "error": "no cluster running"}
            pid = self.cluster.signal(msg["name"], int(msg["sig"]))
            return {"ok": True, "pid": pid}
        if op == "restarts":
            return {"ok": True, "restarts": list(self.cluster.restarts) if self.cluster else []}
        if op == "bulk":
            return {"ok": True}
        if op == "profile":
            if not self.profile_cmd:
                return {"ok": False, "error": "agent started without a profile command"}
            out = Path(msg["out"])
            run = subprocess.run(self.profile_cmd + ["--out", str(out), *msg.get("args", [])],
                                 capture_output=True, text=True, timeout=1800)
            if run.returncode != 0:
                return {"ok": False, "error": run.stderr[-2000:]}
            return {"ok": True, "profile": json.loads(out.read_text())}
        return {"ok": False, "error": f"unknown op {op!r}"}

    def stop(self) -> None:
        if self.cluster is not None:
            self.cluster.stop()
            self.cluster = None

    def serve(self, wait_for_head_s: float) -> int:
        self.dir.mkdir(parents=True, exist_ok=True)
        key = secrets.token_bytes(32)
        listener = Listener(("0.0.0.0", 0), authkey=key)
        port = listener.address[1]
        write_private(self.dir / TAIL_FILE, {"host": short_host(), "port": port,
                                             "key": key.hex(), "gpus": gpu_names(),
                                             "pid": os.getpid()})
        print(f"agent on {short_host()}:{port}, GPUs {gpu_names()}", flush=True)
        # Listener.accept() has no timeout of its own; poll the socket underneath it. A
        # connection without the key (a port scan, say) is refused and we keep waiting.
        listener._listener._socket.settimeout(1.0)
        deadline = time.monotonic() + wait_for_head_s
        while True:
            try:
                conn = listener.accept()
                break
            except TimeoutError:
                if time.monotonic() > deadline:
                    print("head never connected", flush=True)
                    listener.close()
                    self._withdraw(port)
                    return 1
            except (AuthenticationError, EOFError, ConnectionError) as e:
                print(f"refused a connection: {type(e).__name__}", flush=True)
        print("head connected", flush=True)
        try:
            while conn.poll(IDLE_LIMIT_S):
                try:
                    msg = conn.recv()
                except EOFError:
                    break
                if msg.get("op") == "exit":
                    self.stop()
                    conn.send({"ok": True})
                    return 0
                try:
                    reply = self.handle(msg)
                except Exception as e:          # report it; the head decides what to do
                    reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                if msg.get("op") == "bulk":
                    conn.recv_bytes()           # the payload follows the header
                conn.send(reply)
            print("head went quiet or disconnected; stopping", flush=True)
            return 1
        finally:
            self.stop()
            listener.close()
            self._withdraw(port)

    def _withdraw(self, port: int) -> None:
        """Remove our announcement, so a later head can't dial a port that is gone (only
        if it is still ours: another agent may have taken the directory since)."""
        path = self.dir / TAIL_FILE
        try:
            if json.loads(path.read_text()).get("port") == port:
                path.unlink()
        except (OSError, ValueError):
            pass


# ---------------------------------------------------------------------- head side

class Peer:
    """The head's handle on the tail agent."""

    def __init__(self, directory: str | Path, wait_s: float = 1800):
        self.dir = Path(directory)
        path = self.dir / TAIL_FILE
        deadline = time.monotonic() + wait_s
        while not path.exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f"no tail agent in {self.dir} after {wait_s:.0f}s")
            time.sleep(1.0)
        info = json.loads(path.read_text())
        self.host, self.port, self.gpus = info["host"], info["port"], info["gpus"]
        self.conn = Client((self.host, self.port), authkey=bytes.fromhex(info["key"]))
        self._lock = threading.Lock()
        self._closed = threading.Event()
        threading.Thread(target=self._keepalive, name="peer-ping", daemon=True).start()

    def _keepalive(self) -> None:
        while not self._closed.wait(PING_EVERY_S):
            try:
                self.call("ping")
            except (OSError, EOFError):
                return

    def call(self, op: str, **fields) -> dict:
        with self._lock:
            self.conn.send({"op": op, **fields})
            reply = self.conn.recv()
        if not reply.get("ok"):
            raise RuntimeError(f"tail {op} failed: {reply.get('error')}")
        return reply

    def start(self, config: str | Path, log_dir: str | Path, strategy: str | None = None,
              interval: int | None = None, restart: bool = False,
              hosts: list[str] | None = None) -> list[str]:
        """Start the tail's processes of this config (those on `hosts`, by default the
        tail machine's own names). Returns their names."""
        env = {k: os.environ[k] for k in ("RELAYLM_PORT_BASE",) if k in os.environ}
        return self.call("start", config=str(Path(config).resolve()),
                         log_dir=str(Path(log_dir).resolve()), strategy=strategy,
                         interval=interval, restart=restart, env=env, hosts=hosts)["started"]

    def stop(self) -> None:
        self.call("stop")

    def signal(self, name: str, sig: int) -> int:
        return self.call("signal", name=name, sig=int(sig))["pid"]

    def restarts(self) -> list:
        return self.call("restarts")["restarts"]

    def profile(self, out: str | Path, args: list[str] | None = None) -> dict:
        """Run scripts/profile_layers.py on the tail (extra arguments appended)."""
        return self.call("profile", out=str(Path(out).resolve()), args=args or [])["profile"]

    def netcheck(self, pings: int = 200, megabytes: int = 256) -> dict:
        """Round trip of a small message and bulk throughput to the tail, over TCP."""
        rtts = []
        for _ in range(pings):
            start = time.perf_counter()
            self.call("ping")
            rtts.append((time.perf_counter() - start) * 1000)
        payload = bytes(1 << 20)
        start = time.perf_counter()
        for _ in range(megabytes // 16):
            with self._lock:
                self.conn.send({"op": "bulk"})
                self.conn.send_bytes(payload * 16)
                self.conn.recv()
        seconds = time.perf_counter() - start
        rtts.sort()
        return {"rtt_ms_p50": round(statistics.median(rtts), 3),
                "rtt_ms_p99": round(rtts[int(0.99 * (len(rtts) - 1))], 3),
                "throughput_mb_s": round(megabytes / seconds, 1)}

    def close(self) -> None:
        self._closed.set()
        try:
            with self._lock:
                self.conn.send({"op": "exit"})
                self.conn.recv()
        except (OSError, EOFError):
            pass
        self.conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="two-machine helper")
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("agent", help="run the tail agent")
    a.add_argument("--dir", required=True)
    a.add_argument("--wait-for-head-s", type=float, default=1800)
    a.add_argument("--profile-config", default=None,
                   help="config whose model the profile op measures")
    args = parser.parse_args(argv)
    directory = Path(args.dir)
    directory.mkdir(parents=True, exist_ok=True)
    profile_cmd = None
    if args.profile_config:
        script = Path(__file__).resolve().parents[1] / "scripts" / "profile_layers.py"
        profile_cmd = [sys.executable, str(script), "--config", args.profile_config]
    agent = Agent(directory, profile_cmd)
    signals.signal(signals.SIGTERM, lambda *_: (agent.stop(), sys.exit(1)))
    return agent.serve(args.wait_for_head_s)


if __name__ == "__main__":
    sys.exit(main())
