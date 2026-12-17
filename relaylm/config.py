"""Cluster configuration, loaded from a TOML file (see configs/)."""

from __future__ import annotations

import os
import socket
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

ROLES = ("stage", "standby")
REPLAY_MODES = ("exact", "prefill")
STRATEGIES = ("A", "B", "C")

# Exit code of a worker whose incarnation the coordinator declared failed. The launcher
# restarts it; it is not a crash.
EXIT_FENCED = 3
# Exit code of a coordinator that can no longer write its log: it stops rather than run
# on without durability, and the launcher restarts it from what the log holds.
EXIT_LOG_FAILED = 4


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    name: str
    revision: str = "main"
    dtype: str = "float32"
    # Activations between stages. "float16" halves the bytes but changes results, so it
    # is a separate, labelled mode for the network-cost experiment only (plan correction 3).
    wire_dtype: str = "float32"


@dataclass(frozen=True)
class Timing:
    heartbeat_interval_s: float = 0.5
    lease_s: float = 2.0
    # Extra wait on top of the lease before declaring failure. Leases are measured only on
    # the coordinator's clock, so this absorbs network delay and scheduling jitter.
    safety_margin_s: float = 0.5
    # A micro-batch with no result after this long is treated as lost: the coordinator
    # installs a new epoch and replays. Crashes and pauses are caught sooner by leases.
    step_timeout_s: float = 30.0
    # How long a stage may take to apply Reconfigure, including a spare loading weights.
    reconfigure_timeout_s: float = 120.0
    # A micro-batch with no result after this long is sent again (same epoch and batch id;
    # stages make a repeat harmless). Covers lost messages without a reconfiguration.
    # 0 = never.
    retry_after_s: float = 5.0


@dataclass(frozen=True)
class SchedulerConfig:
    # Micro-batch groups in flight at once; 0 = one per stage, enough to keep every
    # stage busy. Each request belongs to one group for its whole life.
    microbatches: int = 0
    max_batch_requests: int = 32      # requests per micro-batch
    max_batch_tokens: int = 4096      # tokens per micro-batch iteration (prompt tokens + 1 per decode)
    max_new_tokens: int = 64          # used when a request doesn't say
    # How requests rebuild their KV cache after a reconfiguration (strategy A).
    # exact: the prompt, then each generated token one step at a time, so the cache is
    #   rebuilt by the same operations as before (bit-identical at batch size 1).
    # prefill: prompt plus generated tokens in one pass. Faster, but the different shapes
    #   can change rounding, so outputs may diverge; report match rate.
    replay: str = "exact"
    # continuous: requests join and leave every iteration. static: a batch is formed from
    # what is waiting and runs until every request in it finishes (a baseline for E4).
    batching: str = "continuous"


@dataclass(frozen=True)
class RecoveryConfig:
    # What a replacement stage rebuilds its KV cache from after a failure.
    # A: nothing; every running request replays from the prompt.
    # B: the failed stage is restarted on the same GPU and restores the KV checkpoints it
    #    wrote to node-local disk, then replays the steps since the last one.
    # C: the standby holds KV checkpoints in host RAM (streamed by every stage) and the
    #    full model, so it is promoted without loading anything.
    strategy: str = "A"
    checkpoint_interval: int = 4      # B and C: checkpoint after every k-th step
    # B: where stages write checkpoints; "" = $RELAYLM_CHECKPOINT_DIR, else the temp dir.
    checkpoint_dir: str = ""
    # B: how long to wait for the failed stage to come back before using another spare.
    restart_wait_s: float = 60.0
    # The standby loads every layer at startup, so a promotion loads nothing.
    standby_preload: bool = True


@dataclass(frozen=True)
class ProxyConfig:
    # Processes ("coordinator" or worker ids) whose incoming calls pass a delay/drop
    # proxy listening on their port + port_offset (see relaylm/proxy.py).
    targets: tuple[str, ...] = ()
    port_offset: int = 1000
    delay_ms: float = 0.0
    jitter_ms: float = 0.0
    drop: float = 0.0                  # probability that a call is lost
    methods: tuple[str, ...] = ("Forward", "ReportTokens")   # calls that get faults
    seed: int = 0


@dataclass(frozen=True)
class CoordinatorConfig:
    host: str
    port: int
    # Write-ahead log; "" = none (a coordinator restart then loses every request).
    wal: str = ""
    # A request whose client stream ended keeps running this long, so the client can
    # come back (resume_from_step); then it is cancelled.
    resume_grace_s: float = 10.0
    proxy_port: int | None = None      # others connect here when behind the proxy
    # Client streams (Submit) open at once; more are refused with RESOURCE_EXHAUSTED.
    # Each holds a server thread for its whole generation, so the cap keeps threads free
    # for heartbeats and token reports: without it, enough clients starve the heartbeats
    # and healthy workers are declared failed.
    max_client_streams: int = 64

    @property
    def address(self) -> str:
        """Where other processes reach it (the proxy, if it has one)."""
        return f"{self.host}:{self.proxy_port or self.port}"

    @property
    def direct_address(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass(frozen=True)
class WorkerConfig:
    id: str
    role: str
    host: str
    port: int
    gpu: int | None = None
    layers: tuple[int, int] | None = None  # [start, end); None for the standby
    proxy_port: int | None = None          # others connect here when behind the proxy

    @property
    def address(self) -> str:
        """Where other processes reach it (the proxy, if it has one)."""
        return f"{self.host}:{self.proxy_port or self.port}"

    @property
    def direct_address(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass(frozen=True)
class ClusterConfig:
    model: ModelConfig
    timing: Timing
    coordinator: CoordinatorConfig
    workers: tuple[WorkerConfig, ...]
    scheduler: SchedulerConfig = SchedulerConfig()
    recovery: RecoveryConfig = RecoveryConfig()
    proxy: ProxyConfig = ProxyConfig()
    source: Path | None = None

    @property
    def microbatches(self) -> int:
        return self.scheduler.microbatches or len(self.stages)

    def worker(self, worker_id: str) -> WorkerConfig:
        for w in self.workers:
            if w.id == worker_id:
                return w
        raise ConfigError(f"no worker named {worker_id!r} in config")

    @property
    def stages(self) -> tuple[WorkerConfig, ...]:
        return tuple(w for w in self.workers if w.role == "stage")


def _host(value: str) -> str:
    # "auto" = this machine's hostname, so one config works on any SLURM node.
    return socket.gethostname() if value == "auto" else value


def _apply_port_base(data: dict) -> dict:
    """RELAYLM_PORT_BASE=N renumbers ports: coordinator N, workers N+1, N+2, ...

    Lets two jobs share a node without port clashes (the SLURM scripts set it from the
    job id). Child processes inherit the variable, so every process agrees.
    """
    base = os.environ.get("RELAYLM_PORT_BASE")
    if not base:
        return data
    base = int(base)
    data = {**data, "coordinator": {**data["coordinator"], "port": base}}
    data["workers"] = [{**w, "port": base + 1 + i} for i, w in enumerate(data["workers"])]
    return data


def parse(data: dict, source: Path | None = None) -> ClusterConfig:
    data = _apply_port_base(data)
    try:
        model = ModelConfig(**data["model"])
        timing = Timing(**data.get("timing", {}))
        scheduler = SchedulerConfig(**data.get("scheduler", {}))
        recovery = RecoveryConfig(**data.get("recovery", {}))
        px = dict(data.get("proxy", {}))
        for key in ("targets", "methods"):
            if key in px:
                px[key] = tuple(px[key])
        proxy = ProxyConfig(**px)
        c = data["coordinator"]
        coordinator = CoordinatorConfig(
            host=_host(c["host"]), port=int(c["port"]), wal=c.get("wal", ""),
            resume_grace_s=float(c.get("resume_grace_s", 10.0)),
            max_client_streams=int(c.get("max_client_streams", 64)),
            proxy_port=int(c["port"]) + proxy.port_offset
            if "coordinator" in proxy.targets else None)
        workers = tuple(
            WorkerConfig(
                id=w["id"],
                role=w["role"],
                host=_host(w["host"]),
                port=int(w["port"]),
                gpu=w.get("gpu"),
                layers=tuple(w["layers"]) if "layers" in w else None,
                proxy_port=int(w["port"]) + proxy.port_offset
                if w["id"] in proxy.targets else None,
            )
            for w in data["workers"]
        )
    except (KeyError, TypeError) as e:
        raise ConfigError(f"malformed config: {e}") from e

    config = ClusterConfig(model, timing, coordinator, workers, scheduler, recovery, proxy,
                           source)
    validate(config)
    return config


def with_overrides(config: ClusterConfig, microbatches: int | None = None,
                   strategy: str | None = None,
                   checkpoint_interval: int | None = None) -> ClusterConfig:
    if microbatches is not None:
        if microbatches < 0:
            raise ConfigError("microbatches must be >= 0")
        config = replace(config, scheduler=replace(config.scheduler, microbatches=microbatches))
    rec = config.recovery
    if strategy is not None:
        rec = replace(rec, strategy=strategy)
    if checkpoint_interval is not None:
        rec = replace(rec, checkpoint_interval=checkpoint_interval)
    if rec is not config.recovery:
        config = replace(config, recovery=rec)
        validate(config)
    return config


def checkpoint_root(config: ClusterConfig) -> Path:
    """Where strategy B checkpoints go on this machine."""
    import tempfile

    path = (config.recovery.checkpoint_dir or os.environ.get("RELAYLM_CHECKPOINT_DIR")
            or str(Path(tempfile.gettempdir()) / f"relaylm-ckpt-{os.getuid()}"))
    return Path(path)


def to_toml(data: dict) -> str:
    """Write a config dict (as tomllib reads it) back as TOML: tables, then [[workers]]."""
    def val(v):
        if isinstance(v, str):
            return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(val(x) for x in v) + "]"
        return repr(v) if isinstance(v, float) else str(v)

    out = []
    for section, table in data.items():
        if section == "workers":
            continue
        out.append(f"[{section}]")
        out += [f"{k} = {val(v)}" for k, v in table.items()]
        out.append("")
    for w in data.get("workers", []):
        out.append("[[workers]]")
        out += [f"{k} = {val(v)}" for k, v in w.items()]
        out.append("")
    return "\n".join(out)


def load(path: str | Path) -> ClusterConfig:
    path = Path(path)
    with path.open("rb") as f:
        return parse(tomllib.load(f), source=path.resolve())


def validate(config: ClusterConfig) -> None:
    t = config.timing
    if t.heartbeat_interval_s <= 0 or t.lease_s <= 0 or t.safety_margin_s < 0:
        raise ConfigError("timing values must be positive")
    if t.lease_s < 2 * t.heartbeat_interval_s:
        raise ConfigError("lease_s must cover at least two heartbeat intervals")
    if t.retry_after_s < 0 or config.coordinator.resume_grace_s < 0:
        raise ConfigError("retry_after_s and resume_grace_s must be >= 0")
    if config.coordinator.max_client_streams < 1:
        raise ConfigError("coordinator.max_client_streams must be >= 1")
    if t.step_timeout_s <= t.lease_s + t.safety_margin_s or t.reconfigure_timeout_s <= 0:
        raise ConfigError("step_timeout_s must be longer than lease_s + safety_margin_s, "
                          "so leases catch crashes first")

    ids = [w.id for w in config.workers]
    if len(set(ids)) != len(ids):
        raise ConfigError("worker ids must be unique")
    c = config.coordinator
    endpoints = [w.direct_address for w in config.workers] + [c.direct_address]
    endpoints += [x.address for x in (*config.workers, c) if x.proxy_port]
    if len(set(endpoints)) != len(endpoints):
        raise ConfigError("every process (and proxy) needs its own host:port")
    px = config.proxy
    unknown = set(px.targets) - set(ids) - {"coordinator"}
    if unknown:
        raise ConfigError(f"proxy targets {sorted(unknown)} are not in the config")
    if not 0 <= px.drop < 1 or px.delay_ms < 0 or px.jitter_ms < 0:
        raise ConfigError("proxy drop must be in [0, 1), delays >= 0")

    for w in config.workers:
        if w.role not in ROLES:
            raise ConfigError(f"{w.id}: role must be one of {ROLES}")
        if w.role == "stage" and w.layers is None:
            raise ConfigError(f"{w.id}: a stage needs a layer range")
        if w.role == "standby" and w.layers is not None:
            raise ConfigError(f"{w.id}: the standby holds all layers; give it no layer range")

    s = config.scheduler
    if s.microbatches < 0 or s.max_batch_requests < 1 or s.max_batch_tokens < 1 \
            or s.max_new_tokens < 1:
        raise ConfigError("scheduler values must be positive (microbatches may be 0)")
    if s.replay not in REPLAY_MODES:
        raise ConfigError(f"scheduler.replay must be one of {REPLAY_MODES}")
    if s.batching not in ("continuous", "static"):
        raise ConfigError("scheduler.batching must be continuous or static")

    if config.model.wire_dtype not in ("float32", "float16"):
        raise ConfigError("model.wire_dtype must be float32 or float16")

    r = config.recovery
    if r.strategy not in STRATEGIES:
        raise ConfigError(f"recovery.strategy must be one of {STRATEGIES}")
    if r.checkpoint_interval < 1 or r.restart_wait_s < 0:
        raise ConfigError("recovery.checkpoint_interval must be >= 1, restart_wait_s >= 0")

    stages = config.stages
    if not stages:
        raise ConfigError("need at least one stage")
    expected_start = 0
    for w in stages:
        start, end = w.layers
        if start != expected_start or end <= start:
            raise ConfigError(
                f"{w.id}: stage layer ranges must be contiguous and in order "
                f"(expected start {expected_start}, got [{start}, {end}))"
            )
        expected_start = end
