"""Stage or standby worker process.

    python -m relaylm.stage.server --config configs/local.toml --worker stage0

A stage loads its layer range at startup, then waits for the coordinator to configure it.
The standby loads every layer at startup (recovery.standby_preload), so it can take over
any stage's range without loading anything, and keeps the KV checkpoints stages stream
to it (strategy C). Every stage can write its own checkpoints to local disk (strategy B).

If the coordinator rejects this process's heartbeat (it was declared failed, for example
after a pause longer than its lease), the worker stops taking work and exits with code 3,
so a supervisor can restart it as a new incarnation.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from concurrent import futures

import grpc

from relaylm import config as cfg
from relaylm import log as relaylog
from relaylm.channels import SERVER_OPTIONS, channel
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc
from relaylm.stage.checkpoints import DiskStore
from relaylm.stage.runtime import StageRuntime

log = logging.getLogger("stage")

EXIT_FENCED = cfg.EXIT_FENCED


class StageService(pb_grpc.StageServicer):
    def __init__(self, runtime: StageRuntime):
        self.runtime = runtime

    def Forward(self, request, context):
        return self.runtime.forward(request)

    def Reconfigure(self, request, context):
        return self.runtime.reconfigure(request)

    def Release(self, request, context):
        return self.runtime.release(request)

    def GrantCredit(self, request, context):
        context.abort(grpc.StatusCode.UNIMPLEMENTED,
                      "credit-based flow control is a tier-3 feature")


class StandbyService(pb_grpc.StandbyServicer):
    def __init__(self, runtime: StageRuntime):
        self.runtime = runtime

    def StreamCheckpoints(self, request_iterator, context):
        context.abort(grpc.StatusCode.UNIMPLEMENTED, "use PutCheckpoints")

    def PutCheckpoints(self, request, context):
        return self.runtime.put_checkpoints(request)

    def ListCheckpoints(self, request, context):
        return self.runtime.list_checkpoints(request)


class Heartbeater:
    """Sends a heartbeat every interval and remembers the coordinator's answer."""

    def __init__(self, coordinator_address: str, worker: cfg.WorkerConfig, interval_s: float,
                 gpu_name: str, incarnation: int | None = None):
        self.worker = worker
        self.interval_s = interval_s
        self.request = pb.HeartbeatRequest(
            worker_id=worker.id, role=worker.role, address=worker.address,
            gpu_name=gpu_name, incarnation=incarnation or time.time_ns(),
        )
        self._channel = channel(coordinator_address)
        self._stub = pb_grpc.CoordinatorStub(self._channel)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)
        self.registered = threading.Event()
        self.fenced = threading.Event()  # coordinator declared this incarnation failed
        self.sent = 0
        self.epoch_seen = lambda: 0
        self.stats = lambda: {}
        self.on_fenced = lambda: None
        self.running = threading.Event()   # cleared while frozen (fault tests)
        self.running.set()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.running.set()
        self._thread.join()
        self._channel.close()

    def _run(self) -> None:
        unreachable_logged = False
        while True:
            self.running.wait()
            if self._stop.is_set():
                return
            try:
                self.request.epoch_seen = self.epoch_seen()
                self.request.stats.clear()
                self.request.stats.update({k: float(v) for k, v in self.stats().items()})
                reply = self._stub.Heartbeat(self.request, timeout=self.interval_s)
                self.sent += 1
                unreachable_logged = False
                if not reply.accepted:
                    if not self.fenced.is_set():
                        log.error("coordinator rejected heartbeat: %s", reply.reason)
                        self.fenced.set()
                        self.on_fenced()
                elif not self.registered.is_set():
                    log.info("registered with coordinator (lease %d ms, epoch %d)",
                             reply.lease_ms, reply.current_epoch)
                    self.registered.set()
            except grpc.RpcError as e:
                if not unreachable_logged:
                    log.warning("coordinator unreachable: %s", e.code().name)
                    unreachable_logged = True
            if self._stop.wait(self.interval_s):
                return


def pick_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    return torch.device("cpu"), "cpu"


def set_torch_threads(config: cfg.ClusterConfig, spec: cfg.WorkerConfig, device) -> int:
    """Give each stage process a fair share of CPU threads.

    By default every process uses all cores, so stages on one machine fight for them and
    can't overlap. On a GPU the CPU only launches kernels, so one thread is enough.
    RELAYLM_TORCH_THREADS overrides.
    """
    import os

    import torch

    threads = int(os.environ.get("RELAYLM_TORCH_THREADS", "0"))
    if not threads:
        if device.type == "cuda":
            threads = 1
        else:
            neighbours = sum(1 for w in config.stages if w.host == spec.host)
            threads = max(1, (os.cpu_count() or 1) // max(1, neighbours))
    torch.set_num_threads(threads)
    return threads


class Worker:
    """A stage or standby process. load_model=False gives a worker that can't serve layers
    (heartbeat tests)."""

    def __init__(self, config: cfg.ClusterConfig, worker_id: str, port: int | None = None,
                 coordinator_address: str | None = None, gpu_name: str | None = None,
                 load_model: bool = True):
        self.spec = config.worker(worker_id)
        model, loader, disk, pin, preload, full = None, None, None, False, None, False
        if load_model:
            loader, detected, model_spec, device, preload, full = self._make_loader(config)
            gpu_name = gpu_name or detected
            pin = device.type == "cuda"
            if self.spec.role == "stage":
                start = time.perf_counter()
                model = loader(*self.spec.layers)
                log.info("%s loaded layers %s on %s in %.1fs", self.spec.id,
                         list(self.spec.layers), detected, time.perf_counter() - start)
            disk = DiskStore(cfg.checkpoint_root(config), worker_id, model_spec.num_kv_heads,
                             model_spec.head_dim)
        elif gpu_name is None:
            gpu_name = pick_device()[1]
        self.runtime = StageRuntime(worker_id, model, loader, disk=disk, pin_memory=pin,
                                    wire_dtype=config.model.wire_dtype, preload=preload,
                                    full=full,
                                    reconfigure_timeout_s=config.timing.reconfigure_timeout_s)

        self._port = self.spec.port if port is None else port
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=16),
                                   options=SERVER_OPTIONS)
        pb_grpc.add_StageServicer_to_server(StageService(self.runtime), self._server)
        pb_grpc.add_StandbyServicer_to_server(StandbyService(self.runtime), self._server)
        self.heartbeater = Heartbeater(
            coordinator_address or config.coordinator.address, self.spec,
            config.timing.heartbeat_interval_s, gpu_name or "unknown",
        )
        self.heartbeater.epoch_seen = lambda: self.runtime.epoch_seen
        self.heartbeater.stats = lambda: dict(self.runtime.stats)
        self.heartbeater.on_fenced = self.runtime.fence
        self.port: int | None = None

    def _make_loader(self, config: cfg.ClusterConfig):
        from relaylm.determinism import enable_determinism
        from relaylm.model.qwen2 import StageModel
        from relaylm.model.spec import ModelSpec, resolve_model_dir
        from relaylm.model.weights import load_tensors, stage_tensor_names

        enable_determinism(0)
        device, detected = pick_device()
        set_torch_threads(config, self.spec, device)
        model_dir = resolve_model_dir(config.model.name, config.model.revision)
        spec = ModelSpec.from_dir(model_dir)

        def everything():
            """Load every layer; returns a loader that builds any stage from them."""
            import torch

            names = stage_tensor_names(0, spec.num_layers, spec.num_layers,
                                       spec.tie_word_embeddings)
            weights = load_tensors(model_dir, names, torch.float32, device)

            def from_memory(layer_start: int, layer_end: int) -> StageModel:
                return StageModel(spec, layer_start, layer_end, weights, device)
            return from_memory

        preload = everything if config.recovery.standby_preload else None
        if self.spec.role == "standby" and preload is not None:
            start = time.perf_counter()
            load = everything()
            log.info("%s preloaded all %d layers on %s in %.1fs", self.spec.id,
                     spec.num_layers, detected, time.perf_counter() - start)
            return load, detected, spec, device, preload, True

        def load(layer_start: int, layer_end: int) -> StageModel:
            return StageModel.load(model_dir, layer_start, layer_end, device)

        return load, detected, spec, device, preload, False

    @property
    def fenced(self) -> threading.Event:
        return self.heartbeater.fenced

    def freeze(self) -> None:
        """Stop heartbeating and processing, as if SIGSTOPped (in-process fault tests)."""
        self.heartbeater.running.clear()
        self.runtime.running.clear()

    def thaw(self) -> None:
        self.runtime.running.set()
        self.heartbeater.running.set()

    def start(self) -> int:
        self.port = self._server.add_insecure_port(f"[::]:{self._port}")
        if self.port == 0:
            raise RuntimeError(f"could not bind port {self._port}")
        self._server.start()
        self.runtime.start()
        self.heartbeater.start()
        log.info("%s (%s) listening on port %d, layers=%s, gpu=%s", self.spec.id,
                 self.spec.role, self.port, self.spec.layers, self.heartbeater.request.gpu_name)
        return self.port

    def stop(self, grace: float = 1.0) -> None:
        self.heartbeater.stop()
        self._server.stop(grace).wait()
        self.runtime.stop()

    def wait(self) -> None:
        self._server.wait_for_termination()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--worker", required=True, help="worker id from the config")
    args = parser.parse_args(argv)

    relaylog.setup(args.worker)
    worker = Worker(cfg.load(args.config), args.worker)
    worker.start()

    def shutdown(signum, frame):
        log.info("shutting down (signal %d); stats %s", signum, worker.runtime.stats)
        threading.Thread(target=worker.stop, daemon=True).start()

    def exit_when_fenced():
        # Nothing on a fenced worker is worth saving, and tearing gRPC down while its
        # threads still run can abort the process; exit at once with a clear code.
        worker.fenced.wait()
        log.error("fenced by the coordinator; exiting so a new incarnation can rejoin "
                  "(stats %s)", worker.runtime.stats)
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(EXIT_FENCED)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    threading.Thread(target=exit_when_fenced, name="fence-watch", daemon=True).start()
    worker.wait()


if __name__ == "__main__":
    main()
