"""Delay/drop proxy: sits in front of RelayLM processes and forwards their gRPC calls,
adding delay and dropping some messages, from a seeded random generator.

    python -m relaylm.proxy --config <config with a [proxy] section> [--stats logs/run/proxy.json]

The [proxy] section of the config names the processes to put behind a proxy. For each,
the proxy listens on its port + port_offset, and every other process connects there
(ClusterConfig addresses point at the proxy); the process itself still listens on its
own port. The launcher starts the proxy when the config has one.

Only the methods listed in `methods` get faults; everything else is forwarded as is.
gRPC runs over TCP, so on a real network a message is never silently lost; the proxy
makes it happen. A dropped call that returns an Ack (Forward, ReportTokens) is answered
"accepted" without being delivered, so the sender believes it arrived: the hardest case,
recovered only by the coordinator resending the micro-batch (timing.retry_after_s). A
dropped Heartbeat fails with UNAVAILABLE, like a packet that never got an answer.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import signal
import sys
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc

from relaylm import config as cfg
from relaylm import log as relaylog
from relaylm.channels import SERVER_OPTIONS, channel
from relaylm.rpc import relaylm_pb2 as pb

log = logging.getLogger("proxy")

# "/relaylm.rpc.Stage/Forward" -> method descriptor
METHODS = {f"/{svc.full_name}/{m.name}": m
           for svc in pb.DESCRIPTOR.services_by_name.values() for m in svc.methods}
ACCEPTED = pb.Ack(accepted=True).SerializeToString()


def _remaining(context) -> float | None:
    """The caller's deadline, passed on. gRPC reports "no deadline" as ~9e18 seconds,
    which overflows when used as a timeout."""
    left = context.time_remaining()
    return None if left is None or left > 1e6 else left


class Proxy:
    """One listening port in front of one process."""

    def __init__(self, name: str, listen_port: int, target: str, spec: cfg.ProxyConfig):
        self.name, self.listen_port, self.target, self.spec = name, listen_port, target, spec
        self._rng = random.Random(f"{spec.seed}/{name}")
        self._rng_lock = threading.Lock()
        self._channel = channel(target)
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=64),
                                   options=SERVER_OPTIONS)
        self._server.add_generic_rpc_handlers([_Handler(self)])
        self.stats: dict[str, dict[str, float]] = {}
        self._stats_lock = threading.Lock()

    def start(self) -> None:
        if self._server.add_insecure_port(f"[::]:{self.listen_port}") == 0:
            raise RuntimeError(f"proxy for {self.name}: could not bind {self.listen_port}")
        self._server.start()
        log.info("%s: :%d -> %s (delay %.0f±%.0f ms, drop %.3f on %s)", self.name,
                 self.listen_port, self.target, self.spec.delay_ms, self.spec.jitter_ms,
                 self.spec.drop, ", ".join(self.spec.methods) or "nothing")

    def stop(self) -> None:
        self._server.stop(0).wait()
        self._channel.close()

    def _count(self, method: str, key: str, value: float = 1) -> None:
        with self._stats_lock:
            m = self.stats.setdefault(method, {"forwarded": 0, "dropped": 0, "delay_ms": 0.0})
            m[key] += value

    def decide(self) -> tuple[float, bool]:
        """(delay in seconds, drop?) for one faulty call."""
        s = self.spec
        with self._rng_lock:
            delay = s.delay_ms + (self._rng.uniform(-s.jitter_ms, s.jitter_ms)
                                  if s.jitter_ms else 0.0)
            drop = s.drop > 0 and self._rng.random() < s.drop
        return max(0.0, delay) / 1000, drop

    def unary(self, path: str, method):
        call = self._channel.unary_unary(path)        # raw bytes both ways
        faulty = method.name in self.spec.methods
        is_ack = method.output_type.name == "Ack"

        def handle(request: bytes, context):
            if faulty:
                delay, drop = self.decide()
                if delay:
                    time.sleep(delay)
                    self._count(method.name, "delay_ms", delay * 1000)
                if drop:
                    self._count(method.name, "dropped")
                    if is_ack:
                        return ACCEPTED                # the sender thinks it arrived
                    context.abort(grpc.StatusCode.UNAVAILABLE, "dropped by the proxy")
            try:
                reply = call(request, timeout=_remaining(context))
            except grpc.RpcError as e:
                context.abort(e.code(), e.details() or "")
            self._count(method.name, "forwarded")
            return reply

        return handle

    def stream(self, path: str, method):
        call = self._channel.unary_stream(path)

        def handle(request: bytes, context):
            upstream = call(request, timeout=_remaining(context))
            context.add_callback(upstream.cancel)
            try:
                yield from upstream
            except grpc.RpcError as e:
                if e.code() != grpc.StatusCode.CANCELLED:
                    context.abort(e.code(), e.details() or "")
            self._count(method.name, "forwarded")

        return handle


class _Handler(grpc.GenericRpcHandler):
    def __init__(self, proxy: Proxy):
        self.proxy = proxy

    def service(self, details):
        m = METHODS.get(details.method)
        if m is None or m.client_streaming:
            return None
        if m.server_streaming:
            return grpc.unary_stream_rpc_method_handler(self.proxy.stream(details.method, m))
        return grpc.unary_unary_rpc_method_handler(self.proxy.unary(details.method, m))


class ProxyGroup:
    """A proxy for every target in the config's [proxy] section."""

    def __init__(self, config: cfg.ClusterConfig):
        spec = config.proxy
        self.proxies = []
        for name in spec.targets:
            if name == "coordinator":
                c = config.coordinator
                self.proxies.append(Proxy(name, c.proxy_port, c.direct_address, spec))
            else:
                w = config.worker(name)
                self.proxies.append(Proxy(name, w.proxy_port, w.direct_address, spec))

    def start(self) -> "ProxyGroup":
        for p in self.proxies:
            p.start()
        return self

    def stop(self) -> None:
        for p in self.proxies:
            p.stop()

    def stats(self) -> dict:
        return {p.name: p.stats for p in self.proxies}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--stats", default=None, help="write per-method counts here")
    args = parser.parse_args(argv)

    relaylog.setup("proxy")
    config = cfg.load(args.config)
    if not config.proxy.targets:
        print("the config has no [proxy] targets", file=sys.stderr)
        return 2
    group = ProxyGroup(config).start()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    def dump():
        if args.stats:
            Path(args.stats).write_text(json.dumps(group.stats(), indent=1) + "\n")

    while not stop.wait(2.0):
        dump()
    dump()
    log.info("stats %s", group.stats())
    group.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
