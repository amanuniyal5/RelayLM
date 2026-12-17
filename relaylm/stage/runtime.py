"""A stage's data path: accept micro-batches, compute them in order, pass results on.

Forward() only validates and queues, so upstream is never blocked by this stage's compute.
One compute thread owns the model and its KV cache (no locking needed); one sender thread
encodes results and sends them to the next stage, or tokens to the coordinator.

Releases and reconfigurations go through the compute queue too, so they never race with
a forward pass. A reconfiguration installs a new epoch: queued batches of older epochs
are skipped, and the KV cache keeps exactly what the coordinator says (each running
request cut to the length every stage of the new pipeline can provide; nothing at all
for strategy A). A replacement fills its cache from its checkpoints instead. A send
still waiting on a dead or paused neighbour is abandoned as soon as a newer epoch is
announced.

Checkpoints (strategies B and C). After every k-th step of a request the compute thread
copies the KV positions not yet checkpointed and hands them to a checkpoint thread,
which writes them to local disk (B) or sends them to the standby (C). The standby
replies with how much it holds; if a piece was lost or refused, the next checkpoint of
that request starts from there, so the standby's copy never has a hole.

Any worker can act as the standby: it then serves no layers and keeps the checkpoints it
is sent (in host RAM) until it is promoted or the requests finish. A worker armed as the
standby that doesn't hold every layer yet (a restarted stage) loads them in the
background, so its own promotion loads nothing either.

Repeated micro-batches. The coordinator resends a micro-batch whose result is late (a
message may have been lost on the way, anywhere in the pipeline). A stage that already
applied it cuts each request's KV back to where the batch starts and computes it again:
the same inputs on the same KV give the same outputs, and the result travels on, so a
loss further down is repaired too. A batch older than that (the request has moved on)
is dropped.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Callable

import grpc

from relaylm import tensor_codec
from relaylm.channels import channel
from relaylm.model.qwen2 import Slot, StageModel
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc
from relaylm.stage.checkpoints import DiskStore, RamStore, from_records, to_records

log = logging.getLogger("stage")

SEND_TIMEOUT_S = 10.0
CHECKPOINT_TIMEOUT_S = 10.0
# Pieces waiting for the standby go in calls of at most this many bytes (a single larger
# piece, such as a long prompt's KV, goes alone): one prefill of 4096 tokens is 84 MB of
# KV for 10 layers of Qwen2.5-1.5B, and merging several would make one huge message.
CHECKPOINT_MESSAGE_BYTES = 32 * 1024 * 1024
CHECKPOINT_BACKOFF_S = 1.0      # after a failed checkpoint send, skip checkpoints this long
# Extra time per micro-batch, to slow a tiny model down to real-model speed in dry runs
# and demos. Never set in experiments.
STAGE_DELAY_S = float(os.environ.get("RELAYLM_STAGE_DELAY_MS", "0")) / 1000

Loader = Callable[[int, int], StageModel]   # (layer_start, layer_end) -> model


@dataclass(frozen=True)
class Route:
    epoch: int
    next_hop: str        # "" on the last stage
    is_first: bool
    is_last: bool
    coordinator: str


@dataclass(frozen=True)
class CheckpointPlan:
    epoch: int = 0
    interval: int = 0    # every k-th step; 0 = off
    target: str = ""     # strategy C: standby address
    local: bool = False  # strategy B: local disk
    run_id: str = ""
    layers: tuple[int, int] = (0, 0)

    @property
    def active(self) -> bool:
        return self.interval > 0 and bool(self.target or self.local)


class StageRuntime:
    def __init__(self, worker_id: str, model: StageModel | None, loader: Loader | None = None,
                 disk: DiskStore | None = None, pin_memory: bool = False,
                 wire_dtype: str = "float32",
                 preload: Callable[[], Loader] | None = None, full: bool = False,
                 reconfigure_timeout_s: float = 120.0):
        self.worker_id = worker_id
        # How long a Reconfigure call waits for the compute thread to apply it.
        self.reconfigure_timeout_s = reconfigure_timeout_s
        # preload() loads every layer and returns a loader that builds a stage from them;
        # full = that has happened (the configured standby does it at startup).
        self._preload = preload
        self._full = full
        self.wire_dtype = wire_dtype          # activations sent downstream
        self.model = model
        self._loader = loader
        self.disk = disk                      # strategy B checkpoints of this worker's layers
        self.ram = RamStore(pin=pin_memory)   # checkpoints received while acting as standby
        self._route: Route | None = None
        self._announced = 0          # highest epoch a Reconfigure has asked for
        self._standby_epoch = 0      # epoch whose checkpoints this worker accepts (0 = none)
        self._fenced = False
        self._stopping = False
        self._lock = threading.Lock()
        self._work: queue.Queue = queue.Queue()
        self._out: queue.Queue = queue.Queue()
        self._ckpt_q: queue.Queue = queue.Queue()
        self._channels: dict[str, grpc.Channel] = {}   # used by the send thread only
        self._channels_epoch = 0
        self._ckpt_channels: dict[str, grpc.Channel] = {}   # checkpoint thread only
        # Checkpoint state. _plan and _sent belong to the compute thread; _resend is
        # written by the checkpoint thread (single dict operations, atomic in CPython).
        self._plan = CheckpointPlan()
        self._sent: dict[str, int] = {}      # request -> positions handed to the checkpointer
        self._resend: dict[str, int] = {}    # request -> the standby/disk holds only this many
        self._ckpt_paused_until = 0.0
        # Cleared to freeze the worker as if it were SIGSTOPped (in-process fault tests).
        self.running = threading.Event()
        self.running.set()
        self._threads = [threading.Thread(target=self._compute_loop, name="compute", daemon=True),
                         threading.Thread(target=self._send_loop, name="send", daemon=True),
                         threading.Thread(target=self._checkpoint_loop, name="checkpoint",
                                          daemon=True)]
        self.stats = {"batches": 0, "tokens": 0, "compute_s": 0.0, "errors": 0,
                      "reconfigures": 0, "stale_rejected": 0, "stale_dropped": 0,
                      "sends_abandoned": 0, "checkpoints_sent": 0, "checkpoint_bytes": 0,
                      "checkpoint_failures": 0, "checkpoint_resends": 0, "restored_tokens": 0,
                      "checkpoints_stored": 0, "checkpoints_refused": 0, "repeats": 0,
                      "messages_sent": 0, "bytes_sent": 0, "layer_loads": 0,
                      "stages_from_memory": 0, "preloaded": int(full)}

    @property
    def epoch(self) -> int:
        route = self._route
        return route.epoch if route else 0

    @property
    def epoch_seen(self) -> int:
        return max(self.epoch, self._standby_epoch)

    def start(self) -> None:
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self.running.set()
        with self._lock:             # no reconfigure can be queued behind "stop"
            self._stopping = True
            self._work.put(("stop", None))
        self._out.put(None)
        self._ckpt_q.put(None)
        for t in self._threads:
            t.join(timeout=5)
        for ch in [*self._channels.values(), *self._ckpt_channels.values()]:
            ch.close()

    def fence(self) -> None:
        """The coordinator declared this worker failed: refuse all further work."""
        with self._lock:
            self._fenced = True
            self._route = None
            self._standby_epoch = 0

    # -------------------------------------------------------------- RPC entry points

    def _ack(self, accepted: bool, reason: str = "") -> pb.Ack:
        return pb.Ack(accepted=accepted, current_epoch=self.epoch_seen, reason=reason)

    def reconfigure(self, req: pb.ReconfigureRequest) -> pb.Ack:
        self.running.wait()
        if req.worker_id and req.worker_id != self.worker_id:
            return self._ack(False, f"this is {self.worker_id}, not {req.worker_id}")
        if req.role not in ("", "stage", "standby"):
            return self._ack(False, f"unknown role {req.role!r}")
        done: Future = Future()
        with self._lock:
            if self._fenced:
                return self._ack(False, "fenced: declared failed by the coordinator")
            if self._stopping:
                return self._ack(False, "shutting down")
            if req.epoch <= max(self.epoch_seen, self._announced):
                return self._ack(False, f"stale epoch {req.epoch}")
            self._announced = req.epoch
            self._work.put(("reconfigure", (req, done)))
        try:
            return done.result(timeout=self.reconfigure_timeout_s)
        except FutureTimeout:
            log.error("epoch %d: compute thread did not apply the reconfiguration within "
                      "%.0fs", req.epoch, self.reconfigure_timeout_s)
            return self._ack(False, "reconfigure timed out on this worker")

    def forward(self, batch: pb.ForwardBatch) -> pb.Ack:
        self.running.wait()
        route = self._route
        if route is None:
            return self._ack(False, "fenced" if self._fenced else "not configured")
        if batch.epoch != route.epoch or batch.epoch < self._announced:
            # Fencing: an older epoch (or one not installed here yet).
            self.stats["stale_rejected"] += 1
            return self._ack(False, f"epoch {batch.epoch} != current {route.epoch}")
        self._work.put(("forward", batch))
        return self._ack(True)

    def release(self, req: pb.ReleaseRequest) -> pb.Ack:
        self.running.wait()
        if req.epoch < self.epoch:
            return self._ack(False, f"stale epoch {req.epoch}")
        ids = list(req.request_ids)
        self.ram.drop(ids)
        self._work.put(("release", ids))
        return self._ack(True)

    def put_checkpoints(self, batch: pb.CheckpointBatch) -> pb.CheckpointReply:
        """Standby side: store checkpoint pieces of the current epoch."""
        self.running.wait()
        with self._lock:
            ok = (not self._fenced and batch.epoch == self._standby_epoch
                  and batch.run_id == self.ram.run_id)
        held: dict[str, int] = {}
        for p in batch.pieces:
            layers = (p.layer_start, p.layer_end)
            if ok:
                keys = tensor_codec.decode_torch(p.keys)
                values = tensor_codec.decode_torch(p.values)
                held[p.request_id] = self.ram.put(layers, p.request_id, p.token_start,
                                                  to_records(keys, values))
                self.stats["checkpoints_stored"] += 1
            else:
                held[p.request_id] = self.ram.held(layers, p.request_id)
        if not ok:
            self.stats["checkpoints_refused"] += 1
        return pb.CheckpointReply(accepted=ok, current_epoch=self.epoch_seen,
                                  held=[pb.KVLength(request_id=r, kv_length=n)
                                        for r, n in held.items()])

    def list_checkpoints(self, query: pb.CheckpointQuery) -> pb.CheckpointList:
        layers = (query.layer_start, query.layer_end)
        held = self.ram.list(layers) if query.run_id == self.ram.run_id else {}
        if self.disk is not None:
            for rid, n in self.disk.list(layers, query.run_id).items():
                held[rid] = max(n, held.get(rid, 0))
        return pb.CheckpointList(held=[pb.KVLength(request_id=r, kv_length=n)
                                       for r, n in sorted(held.items())])

    # -------------------------------------------------------------- reconfiguration

    def _apply(self, req: pb.ReconfigureRequest) -> pb.Ack:
        """Runs on the compute thread, so no forward pass is in progress."""
        if req.role == "standby":
            return self._apply_standby(req)
        layers = (req.layer_start, req.layer_end)
        model = self.model
        if model is None or (model.layer_start, model.layer_end) != layers:
            if self._loader is None:
                return self._ack(False, "no model loaded on this worker" if model is None else
                                 f"holds layers [{model.layer_start}, {model.layer_end}), "
                                 f"asked for [{layers[0]}, {layers[1]})")
            self.model = model = None      # free the old layers before loading new ones
            start = time.perf_counter()
            # Built from layers already in memory, or read from disk.
            self.stats["stages_from_memory" if self._full else "layer_loads"] += 1
            try:
                model = self._loader(*layers)
            except Exception as e:
                log.exception("could not load layers %s", list(layers))
                return self._ack(False, f"could not load layers {list(layers)}: {e}")
            self.model = model
            log.info("loaded layers [%d, %d) in %.1fs", *layers, time.perf_counter() - start)
        if req.is_first != model.is_first or req.is_last != model.is_last:
            return self._ack(False, "first/last flags don't match the loaded layers")

        keep = {k.request_id: k.kv_length for k in req.keep}
        refusal = self._set_cache(req, layers, keep)
        if refusal:
            log.warning("epoch %d: %s", req.epoch, refusal)
            return self._ack(False, refusal)
        with self._lock:
            if self._fenced:
                return self._ack(False, "fenced: declared failed by the coordinator")
            self._route = Route(req.epoch, req.next_hop, req.is_first, req.is_last,
                                req.coordinator)
            self._standby_epoch = 0
        self._set_plan(req, layers, keep)
        self.stats["reconfigures"] += 1
        kept = sum(keep.values())
        log.info("epoch %d: layers [%d, %d), next hop %s; %s KV of %d requests (%d positions)%s",
                 req.epoch, req.layer_start, req.layer_end,
                 req.next_hop or f"coordinator {req.coordinator}",
                 "restored" if req.restore else "kept", sum(1 for n in keep.values() if n),
                 kept, f"; checkpoints every {req.checkpoint_interval} steps to "
                 f"{req.checkpoint_to or 'local disk'}" if self._plan.active else "")
        return self._ack(True)

    def _set_cache(self, req: pb.ReconfigureRequest, layers, keep: dict[str, int]) -> str:
        """Make the KV cache hold exactly `keep`. Returns a refusal reason, or "".

        Refusals start with "kv:": the coordinator then retries with nothing kept.
        """
        cache = self.model.cache
        if req.restore:
            loaded = {}
            for rid, n in keep.items():
                if not n:
                    continue
                records = self.ram.read(layers, rid, n) if req.run_id == self.ram.run_id \
                    else None
                if records is None and self.disk is not None:
                    records = self.disk.read(layers, rid, n, req.run_id)
                if records is None:
                    return f"kv: no checkpoint of {rid} with {n} positions"
                loaded[rid] = records
            cache.clear()
            for rid, records in loaded.items():
                cache.load(rid, *from_records(records))
                self.stats["restored_tokens"] += records.shape[0]
            return ""
        for rid, n in keep.items():
            if n and cache.length(rid) < n:
                return f"kv: {rid} holds {cache.length(rid)} positions, asked to keep {n}"
        for rid in cache.request_ids():
            n = keep.get(rid, 0)
            if n:
                cache.truncate(rid, n)
            else:
                cache.release(rid)
        return ""

    def _set_plan(self, req: pb.ReconfigureRequest, layers, keep: dict[str, int]) -> None:
        self._plan = CheckpointPlan(req.epoch, req.checkpoint_interval, req.checkpoint_to,
                                    req.checkpoint_local, req.run_id, layers)
        if req.restore and req.checkpoint_local:
            sent = dict(keep)                 # the restored positions are on disk already
        else:
            sent = {rid: min(self._sent.get(rid, 0), n) for rid, n in keep.items()}
        self._sent = {rid: n for rid, n in sent.items() if n}
        self._resend.clear()
        self._ckpt_paused_until = 0.0
        if req.checkpoint_local and self.disk is not None:
            self.disk.set_run(req.run_id)
            self._ckpt_q.put(("retain", list(keep)))
        if not req.restore:
            self.ram.clear()                  # serving layers now, not keeping others' KV

    def _apply_standby(self, req: pb.ReconfigureRequest) -> pb.Ack:
        if self._preload is not None and not self._full:
            # Free the stage's own layers; every layer is loaded next, after the ack.
            self.model = None
            self._work.put(("preload", None))
        if self.model is not None:
            self.model.cache.clear()
        with self._lock:
            if self._fenced:
                return self._ack(False, "fenced: declared failed by the coordinator")
            self._route = None
            self._standby_epoch = req.epoch
        self.ram.set_run(req.run_id)
        self._plan = CheckpointPlan()
        self._sent.clear()
        self.stats["reconfigures"] += 1
        log.info("epoch %d: standby, keeping KV checkpoints (%d MB held)", req.epoch,
                 self.ram.bytes_used() >> 20)
        return self._ack(True)

    # -------------------------------------------------------------- threads

    def _compute_loop(self) -> None:
        # One failed item must not end the thread: a dead compute thread keeps
        # heartbeating, so the coordinator would only notice through step timeouts.
        while True:
            kind, item = self._work.get()
            self.running.wait()
            if kind == "stop":
                return
            try:
                self._compute_item(kind, item)
            except Exception as e:
                self.stats["errors"] += 1
                log.exception("compute thread: %s failed", kind)
                if kind == "reconfigure" and not item[1].done():
                    item[1].set_result(self._ack(False, f"reconfigure failed: {e}"))

    def _compute_item(self, kind: str, item) -> None:
        if kind == "reconfigure":
            req, done = item
            done.set_result(self._apply(req))
            return
        if kind == "preload":
            self._load_everything()
            return
        if kind == "release":
            for rid in item:
                self._sent.pop(rid, None)
                self._resend.pop(rid, None)
            if self._plan.local:
                self._ckpt_q.put(("drop", item))
            if self.model is not None:
                self.model.release(item)
            return
        if self.model is None:
            return
        route = self._route
        if route is None or item.epoch != route.epoch or item.epoch < self._announced:
            self.stats["stale_dropped"] += 1
            return  # reconfigured while queued
        slots = [Slot(s.request_id, s.step, s.num_tokens, s.kv_length) for s in item.slots]
        if not self._prepare_repeat(item.batch_id, slots):
            return
        start = time.perf_counter()
        cache = self.model.cache
        # KV lengths to roll back to if the pass fails (a prefill starts over anyway).
        before = {s.request_id: s.kv_length for s in slots
                  if s.kv_length and s.request_id in cache}
        try:
            if route.is_first:
                out = self.model.forward(slots, token_ids=tensor_codec.decode_torch(item.token_ids))
            else:
                out = self.model.forward(slots, hidden=tensor_codec.decode_torch(item.hidden))
        except Exception:
            self.stats["errors"] += 1
            log.exception("batch %d failed", item.batch_id)
            # Layers that ran before the failure appended KV; cut every layer back to
            # where the batch started, so a resend finds one consistent length.
            for rid, n in before.items():
                if rid in cache:
                    cache.truncate(rid, n)
            return
        if STAGE_DELAY_S:
            time.sleep(STAGE_DELAY_S)
        self.stats["batches"] += 1
        self.stats["tokens"] += sum(s.num_tokens for s in slots)
        self.stats["compute_s"] += time.perf_counter() - start
        self._out.put((route, item, out))
        self._checkpoint(slots)

    def _load_everything(self) -> None:
        if self._full or self._preload is None:
            return
        start = time.perf_counter()
        try:
            self._loader = self._preload()
        except Exception:
            log.exception("could not load every layer; a promotion will load its range")
            return
        self._full = True
        self.stats["preloaded"] = 1
        log.info("standby: loaded every layer in %.1fs", time.perf_counter() - start)

    def _prepare_repeat(self, batch_id: int, slots: list[Slot]) -> bool:
        """If this batch was applied already, cut the KV back so it can run again.
        Returns False for a batch that no longer fits the cache (dropped)."""
        cache = self.model.cache
        repeat = False
        for s in slots:
            have = cache.length(s.request_id) if s.request_id in cache else 0
            if not s.kv_length or have == s.kv_length:
                continue                       # a prefill restarts anyway; or fresh
            if have == s.kv_length + s.num_tokens:
                repeat = True
                continue
            self.stats["stale_dropped"] += 1
            log.warning("batch %d: %s holds %d KV positions, batch expects %d; dropped",
                        batch_id, s.request_id, have, s.kv_length)
            return False
        if repeat:
            for s in slots:
                if s.kv_length and cache.length(s.request_id) > s.kv_length:
                    cache.truncate(s.request_id, s.kv_length)
            self.stats["repeats"] += 1
        return True

    def _checkpoint(self, slots: list[Slot]) -> None:
        """Hand the not yet checkpointed KV of every request at a k-th step over."""
        plan = self._plan
        if not plan.active or time.monotonic() < self._ckpt_paused_until:
            return
        cache = self.model.cache
        pieces = []
        for s in slots:
            if s.step % plan.interval:
                continue
            rid = s.request_id
            end = s.kv_length + s.num_tokens
            start = self._sent.get(rid, 0)
            back = self._resend.pop(rid, None)
            if back is not None and back < start:
                start = back
                self.stats["checkpoint_resends"] += 1
            if start >= end:
                continue
            keys, values = cache.export(rid, start, end)
            pieces.append((rid, s.step, start, end, keys, values))
            self._sent[rid] = end
        if pieces:
            self._ckpt_q.put(("pieces", (plan, pieces)))

    def _checkpoint_loop(self) -> None:
        while True:
            item = self._ckpt_q.get()
            if item is None:
                return
            kind, payload = item
            try:
                if kind == "pieces":
                    plan, pieces = payload
                    # Merge whatever else is waiting for the same plan into one call.
                    while True:
                        try:
                            nxt = self._ckpt_q.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is not None and nxt[0] == "pieces" and nxt[1][0] == plan:
                            pieces += nxt[1][1]
                        else:
                            self._ckpt_q.put(nxt)   # keep it for the next round
                            break
                    if plan.local and self.disk is not None:
                        self._write_local(plan, pieces)
                    if plan.target:
                        self._send_checkpoints(plan, pieces)
                elif kind == "drop" and self.disk is not None:
                    self.disk.drop(payload)
                elif kind == "retain" and self.disk is not None:
                    self.disk.retain(payload)
            except Exception:
                self.stats["checkpoint_failures"] += 1
                log.exception("checkpoint %s failed", kind)

    def _go_back(self, rid: str, held: int) -> None:
        current = self._resend.get(rid)
        self._resend[rid] = held if current is None else min(current, held)

    def _write_local(self, plan: CheckpointPlan, pieces) -> None:
        for rid, _, start, end, keys, values in pieces:
            held = self.disk.put(plan.layers, rid, start, to_records(keys, values))
            if held < end:
                self._go_back(rid, held)
            else:
                self.stats["checkpoints_sent"] += 1
                self.stats["checkpoint_bytes"] += 2 * keys.numel() * keys.element_size()

    def _send_checkpoints(self, plan: CheckpointPlan, pieces) -> None:
        """Send pieces in order, in calls of bounded size. After a failed or refused
        call the rest is not sent; every request resends from what the standby holds."""
        group, size = [], 0
        for i, piece in enumerate(pieces):
            n = 2 * piece[4].numel() * piece[4].element_size()
            if group and size + n > CHECKPOINT_MESSAGE_BYTES:
                if not self._send_checkpoint_call(plan, group):
                    for rid, _, start, *_ in pieces[i:]:
                        self._go_back(rid, start)
                    return
                group, size = [], 0
            group.append(piece)
            size += n
        if group:
            self._send_checkpoint_call(plan, group)

    def _send_checkpoint_call(self, plan: CheckpointPlan, pieces) -> bool:
        msg = pb.CheckpointBatch(epoch=plan.epoch, from_worker=self.worker_id,
                                 run_id=plan.run_id)
        nbytes = 0
        for rid, step, start, end, keys, values in pieces:
            msg.pieces.append(pb.CheckpointKV(
                epoch=plan.epoch, from_worker=self.worker_id, request_id=rid, step=step,
                layer_start=plan.layers[0], layer_end=plan.layers[1], token_start=start,
                token_end=end, keys=tensor_codec.encode(keys),
                values=tensor_codec.encode(values)))
            nbytes += 2 * keys.numel() * keys.element_size()
        if plan.target not in self._ckpt_channels:
            self._ckpt_channels[plan.target] = channel(plan.target)
        stub = pb_grpc.StandbyStub(self._ckpt_channels[plan.target])
        try:
            reply = stub.PutCheckpoints(msg, timeout=CHECKPOINT_TIMEOUT_S)
        except grpc.RpcError as e:
            self.stats["checkpoint_failures"] += 1
            for rid, _, start, *_ in pieces:
                self._go_back(rid, start)
            self._ckpt_paused_until = time.monotonic() + CHECKPOINT_BACKOFF_S
            # A new channel next time: the old one may be backing off from a dead peer.
            self._ckpt_channels.pop(plan.target).close()
            log.warning("checkpoint to %s failed: %s", plan.target, e.code().name)
            return False
        held = {h.request_id: h.kv_length for h in reply.held}
        for rid, _, start, end, *_ in pieces:
            if held.get(rid, 0) < end:
                self._go_back(rid, held.get(rid, 0))
        if reply.accepted:
            self.stats["checkpoints_sent"] += len(pieces)
            self.stats["checkpoint_bytes"] += nbytes
            return True
        self.stats["checkpoint_failures"] += 1
        self._ckpt_paused_until = time.monotonic() + CHECKPOINT_BACKOFF_S
        return False

    def _stub(self, address: str, kind, epoch: int):
        if epoch > self._channels_epoch:
            # New epoch, new connections: a channel to a neighbour that died may still be
            # backing off, and would fail the first sends to its replacement or restart.
            for ch in self._channels.values():
                ch.close()
            self._channels.clear()
            self._channels_epoch = epoch
        if address not in self._channels:
            self._channels[address] = channel(address)
        return kind(self._channels[address])

    def _superseded(self, epoch: int) -> bool:
        return self._announced > epoch or self._fenced

    def _call(self, method, msg, epoch: int):
        """Send msg; give up early if a newer epoch is announced while waiting.

        Without this, a send to a paused neighbour would hold up every later result
        (including the new epoch's) until SEND_TIMEOUT_S runs out.
        """
        call = method.future(msg, timeout=SEND_TIMEOUT_S)
        while True:
            try:
                return call.result(timeout=0.05)
            except grpc.FutureTimeoutError:
                if self._superseded(epoch):
                    call.cancel()
                    self.stats["sends_abandoned"] += 1
                    return None

    def _send_loop(self) -> None:
        while True:
            entry = self._out.get()
            if entry is None:
                return
            self.running.wait()
            route, batch, out = entry
            try:
                if route.is_last:
                    tokens = out.tolist()
                    msg = pb.TokenResult(epoch=batch.epoch, batch_id=batch.batch_id, tokens=[
                        pb.TokenOut(request_id=s.request_id, step=s.step, token_id=t)
                        for s, t in zip(batch.slots, tokens)])
                    method = self._stub(route.coordinator, pb_grpc.CoordinatorStub,
                                        batch.epoch).ReportTokens
                else:
                    if self.wire_dtype == "float16":
                        import torch
                        out = out.to(dtype=torch.float16)
                    msg = pb.ForwardBatch(epoch=batch.epoch, batch_id=batch.batch_id,
                                          slots=batch.slots, hidden=tensor_codec.encode(out))
                    method = self._stub(route.next_hop, pb_grpc.StageStub, batch.epoch).Forward
                self.stats["messages_sent"] += 1
                self.stats["bytes_sent"] += msg.ByteSize()
                ack = self._call(method, msg, batch.epoch)
                if ack is not None and not ack.accepted:
                    (log.debug if ack.reason.startswith("duplicate") else log.warning)(
                        "batch %d (epoch %d) refused downstream: %s", batch.batch_id,
                        batch.epoch, ack.reason)
            except grpc.RpcError as e:
                self.stats["errors"] += 1
                log.warning("could not send batch %d downstream: %s", batch.batch_id,
                            e.code().name)
