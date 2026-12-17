"""Iteration-level scheduler with continuous batching over several micro-batch groups.

Requests are spread over G groups (G = micro-batches in flight). Each group has at most one
micro-batch in the pipeline at a time, because a request's next step needs the token its
previous step produced. With G >= number of stages, every stage can be busy at once.

Whenever a group's tokens come back, the group is rebuilt for the next iteration: finished
requests leave, waiting requests join (continuous batching), and survivors send their
latest token. A new request's first iteration is its prefill (all prompt tokens).

Clients read a request's tokens from its history (events_since / wait), not from a queue,
so a stream that drops can attach again and continue from any step. With a write-ahead
log, a token becomes visible only once it is durable.

Lost messages: a micro-batch with no result after retry_after_s is sent again, with the
same epoch and batch id. A stage that already applied it cuts its KV back and computes it
again (same inputs, same outputs), so a loss further down the pipeline is repaired too;
the coordinator accepts each batch's result once.

Recovery: when the coordinator declares a failure it pauses the scheduler, which forgets
every micro-batch in flight and rejects results of the old epoch. Once the new epoch is
installed, resume() restarts every running request from its restore point: the KV length
every stage of the new pipeline holds for it (0 with strategy A, so the whole prompt
again; a checkpoint with strategies B and C). From there the request rebuilds the rest of
its cache: in "exact" mode one step at a time, feeding back the tokens already sent, so
the cache is rebuilt by the same operations as before. Results for steps the client
already has are compared with what was sent and dropped, so the client sees each token
once and in order.

A restore point L is a step boundary: after step n a request's KV holds prompt + n
positions, so L = prompt + n means step n + 1 comes next. L can be at most
prompt + generated - 1, because step n + 1 is fed generated token n, and at most what
every stage has applied (kv_done: after a replay starts, stages are behind).
"""

from __future__ import annotations

import itertools
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import numpy as np

from relaylm import tensor_codec
from relaylm.rpc import relaylm_pb2 as pb

log = logging.getLogger("scheduler")

# A request still running after this many recoveries fails explicitly instead of looping
# forever (for example, a request that crashes a stage every time).
MAX_RECOVERIES_PER_REQUEST = 10
MAX_RETRIES_PER_BATCH = 5


@dataclass(frozen=True)
class SchedulerSettings:
    microbatches: int
    max_batch_requests: int
    max_batch_tokens: int
    default_max_new_tokens: int
    max_context: int
    replay: str = "exact"
    retry_after_s: float = 0.0        # resend a micro-batch with no result (0 = never)
    batching: str = "continuous"      # or "static": admit only when everything finished


class State(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    id: str
    prompt_ids: list[int]
    max_new_tokens: int
    generated: list[int] = field(default_factory=list)
    durable: int = 0                  # tokens clients may see (logged, if there is a log)
    kv_done: int = 0                  # KV positions every stage of the pipeline has applied
    # Next step to compute. Equal to len(generated) except while replaying after a
    # recovery, when it counts back up from the restore point.
    cursor: int = 0
    prefill_replay: bool = False      # "prefill" replay: next iteration recomputes the rest
    prefill_from: int = 0             # ...starting at this KV position
    recoveries: int = 0
    state: State = State.WAITING
    finish_durable: bool = False      # clients may see that it finished
    group: int | None = None
    cancelled: bool = False
    finish_reason: str = ""
    error: str = ""
    submitted_at: float = 0.0
    first_token_at: float | None = None
    finished_at: float | None = None


@dataclass
class Replay:
    """What one resume() had to recompute, filled in as replayed results come back."""
    epoch: int
    started_at: float
    requests: int = 0                 # running requests that lost their KV cache
    tokens: int = 0                   # generated tokens to recompute
    kept: int = 0                     # KV positions kept or restored instead
    recomputed: int = 0
    mismatches: int = 0               # recomputed tokens that differ from the sent ones
    pending: set = field(default_factory=set)   # requests not yet back where they were
    caught_up_at: float | None = None

    @property
    def catch_up_s(self) -> float | None:
        return None if self.caught_up_at is None else self.caught_up_at - self.started_at


@dataclass
class _InFlight:
    group: int
    expected: dict[str, int]          # request id -> step
    sent_at: float                    # first send (step timeout)
    last_sent: float                  # latest send (retries)
    msg: pb.ForwardBatch
    attempts: int = 1


Logger = Callable[[dict, Callable[[], None] | None], None]


class Scheduler:
    def __init__(self, settings: SchedulerSettings, eos_ids: set[int],
                 send: Callable[[pb.ForwardBatch], bool],
                 release: Callable[[list[str]], None], clock=time.monotonic,
                 on_lost: Callable[[str], None] = lambda reason: None,
                 log_record: Logger | None = None):
        self.settings = settings
        self._on_lost = on_lost
        self.eos_ids = set(eos_ids)
        self._send = send
        self._release = release
        self._clock = clock
        self._log = log_record            # write-ahead log; None = tokens are visible at once
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)      # scheduler loop
        self._news = threading.Condition(self._lock)    # client streams
        self._requests: dict[str, Request] = {}
        self._finished: dict[str, Request] = {}         # kept so a client can come back
        self._waiting: deque[Request] = deque()
        self._groups: list[list[str]] = [[] for _ in range(settings.microbatches)]
        self._busy: list[int | None] = [None] * settings.microbatches  # batch id in flight
        self._inflight: dict[int, _InFlight] = {}
        self._batch_ids = itertools.count(1)
        self._epoch = 0          # 0 = paused: nothing is sent and every result is refused
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="scheduler", daemon=True)
        self.replay: Replay | None = None     # latest resume() after a pause
        self.stats = {"batches": 0, "tokens": 0, "finished": 0, "recoveries": 0,
                      "replayed_tokens": 0, "replay_mismatches": 0, "stale_rejected": 0,
                      "duplicates_rejected": 0, "send_failures": 0, "retries": 0}

    # -------------------------------------------------------------- lifecycle

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
            self._news.notify_all()
        self._thread.join(timeout=5)

    @property
    def epoch(self) -> int:
        return self._epoch

    def set_epoch(self, epoch: int) -> None:
        """First configuration: start scheduling under this epoch."""
        self.resume(epoch)

    def pause(self) -> None:
        """Stop sending and fence the current epoch: its batches count as lost."""
        with self._cv:
            if self._epoch:
                log.info("paused at epoch %d with %d micro-batches in flight", self._epoch,
                         len(self._inflight))
            self._epoch = 0
            self._inflight.clear()
            self._busy = [None] * self.settings.microbatches
            self._cv.notify_all()

    def restore_bounds(self) -> dict[str, tuple[int, int]]:
        """Running requests -> (prompt tokens, latest possible restore point): the KV a
        surviving stage is sure to hold, and that a next step can continue from."""
        with self._cv:
            out = {}
            for r in self._requests.values():
                if r.state is State.RUNNING:
                    p, g = len(r.prompt_ids), len(r.generated)
                    out[r.id] = (p, min(p + g - 1, r.kv_done) if g else 0)
            return out

    def resume(self, epoch: int, restore: dict[str, int] | None = None) -> Replay:
        """Start scheduling under a new epoch. `restore` maps running requests to the KV
        length every stage still holds for them; missing ones start from the prompt (see
        the module docstring)."""
        restore = restore or {}
        released = []
        with self._cv:
            if epoch <= self._epoch:
                raise ValueError(f"epoch {epoch} is not newer than {self._epoch}")
            now = self._clock()
            replay = Replay(epoch, now)
            for r in list(self._requests.values()):
                if r.state is not State.RUNNING:
                    continue
                if r.cancelled:
                    self._finish(r, "cancelled")
                    released.append(r.id)
                    continue
                r.recoveries += 1
                if r.recoveries > MAX_RECOVERIES_PER_REQUEST:
                    self._finish(r, "error",
                                 error=f"gave up after {MAX_RECOVERIES_PER_REQUEST} recoveries")
                    released.append(r.id)
                    continue
                p, n = len(r.prompt_ids), len(r.generated)
                kv = restore.get(r.id, 0)
                if not p <= kv <= p + n - 1:
                    kv = 0
                first = kv - p + 1 if kv else 0     # first step to compute again
                replay.requests += 1
                replay.tokens += n - first
                replay.kept += kv
                r.cursor, r.prefill_replay, r.prefill_from = first, False, kv
                r.kv_done = kv
                if first < n:
                    replay.pending.add(r.id)
                    if self.settings.replay == "prefill":
                        r.cursor, r.prefill_replay = n, True
            if not replay.pending:
                replay.caught_up_at = now
            if replay.requests:
                self.stats["recoveries"] += 1
            self.replay = replay
            self._epoch = epoch
            # Batches of older epochs are refused everywhere now; don't wait for them.
            self._inflight.clear()
            self._busy = [None] * self.settings.microbatches
            self._cv.notify_all()
        if replay.requests:
            log.info("epoch %d: replaying %d requests (%d generated tokens, %s mode, "
                     "%d KV positions kept)", epoch, replay.requests, replay.tokens,
                     self.settings.replay, replay.kept)
        if released:
            self._release(released)
        return replay

    def oldest_inflight_age(self) -> float:
        """Seconds since the oldest micro-batch still in flight was first sent (0 if none)."""
        with self._cv:
            if not self._inflight:
                return 0.0
            return self._clock() - min(b.sent_at for b in self._inflight.values())

    # -------------------------------------------------------------- client side

    def submit(self, req: Request) -> None:
        """Queue a new request. With a log, it must have been logged already."""
        if not req.prompt_ids:
            raise ValueError("empty prompt")
        if len(req.prompt_ids) + req.max_new_tokens > self.settings.max_context:
            raise ValueError(f"prompt ({len(req.prompt_ids)}) + max_new_tokens "
                             f"({req.max_new_tokens}) exceeds {self.settings.max_context}")
        with self._cv:
            if req.id in self._requests or req.id in self._finished:
                raise KeyError(f"request {req.id} already exists")
            req.submitted_at = self._clock()
            self._requests[req.id] = req
            self._waiting.append(req)
            self._cv.notify_all()

    def check(self, req: Request) -> None:
        """Raise ValueError if submit() would refuse this request."""
        if not req.prompt_ids:
            raise ValueError("empty prompt")
        if len(req.prompt_ids) + req.max_new_tokens > self.settings.max_context:
            raise ValueError(f"prompt ({len(req.prompt_ids)}) + max_new_tokens "
                             f"({req.max_new_tokens}) exceeds {self.settings.max_context}")

    def get(self, request_id: str) -> Request | None:
        with self._cv:
            return self._requests.get(request_id) or self._finished.get(request_id)

    def restore_requests(self, running: list[Request], finished: list[Request]) -> None:
        """After a coordinator restart: requests from the log. Running ones go back into
        groups (paused), so the recovery can keep the KV the stages still hold.

        A request's last tokens and its "fin" record are separate log records, so a crash
        between them leaves a request that ended (EOS, or max_new_tokens reached) looking
        unfinished. It is finished here instead of generating past its end; the check is
        the same on every restart, so the log needs no extra record."""
        with self._cv:
            for r in running:
                if r.generated and r.generated[-1] in self.eos_ids:
                    r.finish_reason = "eos"
                elif len(r.generated) >= r.max_new_tokens:
                    r.finish_reason = "length"
            finished = finished + [r for r in running if r.finish_reason in ("eos", "length")]
            running = [r for r in running if r.finish_reason not in ("eos", "length")]
            for r in finished:
                r.state, r.durable, r.finish_durable = State.FINISHED, len(r.generated), True
                self._finished[r.id] = r
            for i, r in enumerate(running):
                r.durable = len(r.generated)
                r.submitted_at = self._clock()
                self._requests[r.id] = r
                if r.generated:
                    r.state, r.group = State.RUNNING, min(
                        range(self.settings.microbatches), key=lambda g: len(self._groups[g]))
                    self._groups[r.group].append(r.id)
                    r.cursor = len(r.generated)
                    # Every logged token was computed by every stage then.
                    r.kv_done = len(r.prompt_ids) + len(r.generated) - 1
                else:
                    self._waiting.append(r)     # nothing computed that is worth keeping
            self._cv.notify_all()

    def events_since(self, request_id: str, step: int) -> tuple[list[pb.TokenEvent], bool]:
        """Events for tokens after `step` that clients may see, and whether that is all."""
        with self._cv:
            r = self._requests.get(request_id) or self._finished.get(request_id)
            if r is None:
                raise KeyError(request_id)
            return self.request_events(r, step)

    def wait(self, request_id: str, step: int, timeout: float) -> None:
        """Block until a token after `step` is visible, the request ends, or timeout."""
        with self._news:
            r = self._requests.get(request_id) or self._finished.get(request_id)
            if r is None:
                return
            self._news.wait_for(lambda: r.durable > step or r.finish_durable or self._stop,
                                timeout)

    @staticmethod
    def request_events(r: Request, step: int) -> tuple[list[pb.TokenEvent], bool]:
        """Call with the lock held (or on a request no other thread touches)."""
        done = r.state is State.FINISHED and r.finish_durable
        out = []
        for i in range(step, r.durable):
            last = done and i == len(r.generated) - 1 and r.finish_reason in ("eos", "length")
            out.append(pb.TokenEvent(request_id=r.id, step=i + 1, token_id=r.generated[i],
                                     finished=last,
                                     finish_reason=r.finish_reason if last else ""))
        if done and not (out and out[-1].finished):
            # No token carries the end (cancelled, error, or the client had them all).
            out.append(pb.TokenEvent(request_id=r.id, step=0, finished=True,
                                     finish_reason=r.finish_reason, error=r.error))
        return out, done

    def cancel(self, request_id: str) -> None:
        released = []
        with self._cv:
            r = self._requests.get(request_id)
            if r is None or r.state is State.FINISHED:
                return
            if r.state is State.WAITING:
                self._waiting.remove(r)
                self._finish(r, "cancelled")
            elif self._busy[r.group] is None:   # not in the pipeline right now
                self._finish(r, "cancelled")
                released.append(r.id)
            else:
                r.cancelled = True              # finished when its tokens come back
        if released:
            self._release(released)

    # -------------------------------------------------------------- pipeline side

    def on_tokens(self, result: pb.TokenResult) -> pb.Ack:
        released = []
        with self._cv:
            if result.epoch != self._epoch:
                self.stats["stale_rejected"] += 1
                return pb.Ack(accepted=False, current_epoch=self._epoch,
                              reason=f"epoch {result.epoch} != current {self._epoch}")
            entry = self._inflight.pop(result.batch_id, None)
            if entry is None:
                self.stats["duplicates_rejected"] += 1
                return pb.Ack(accepted=False, current_epoch=self._epoch,
                              reason="duplicate: batch already answered")
            group, expected = entry.group, entry.expected
            self._busy[group] = None
            now = self._clock()
            answered = set()
            logged, durable, finished = [], {}, []
            for t in result.tokens:
                r = self._requests.get(t.request_id)
                # Accept exactly the next step of a running request: (request, step) dedup.
                if (r is None or r.state is not State.RUNNING
                        or expected.get(t.request_id) != t.step or t.step != r.cursor):
                    continue
                answered.add(r.id)
                r.cursor += 1
                r.kv_done = len(r.prompt_ids) + t.step     # what step t.step leaves behind
                if t.step < len(r.generated):     # replay: the client already has this one
                    self._replayed(r, t.step, t.token_id, now)
                    if r.cancelled:
                        self._finish(r, "cancelled")
                        released.append(r.id)
                    continue
                if r.prefill_replay:
                    r.prefill_replay = False
                    self._caught_up(r, now)
                r.generated.append(t.token_id)
                logged.append([r.id, len(r.generated), t.token_id])
                durable[r.id] = len(r.generated)
                self.stats["tokens"] += 1
                if r.first_token_at is None:
                    r.first_token_at = now
                reason = ("eos" if t.token_id in self.eos_ids
                          else "length" if len(r.generated) >= r.max_new_tokens
                          else "cancelled" if r.cancelled else "")
                if reason:
                    self._finish(r, reason, publish=False)
                    finished.append(r)
                    released.append(r.id)
            for rid in set(expected) - answered:
                r = self._requests.get(rid)
                if r is not None and r.state is State.RUNNING:
                    log.error("batch %d returned no token for %s", result.batch_id, rid)
                    self._finish(r, "error", error="pipeline returned no token")
                    released.append(rid)
            self._publish(logged, durable, finished)
            self._cv.notify_all()
        if released:
            self._release(released)
        return pb.Ack(accepted=True, current_epoch=self._epoch)

    # -------------------------------------------------------------- internals

    def _publish(self, logged: list, durable: dict[str, int], finished: list[Request]) -> None:
        """Make tokens and finishes visible to clients, after logging them if there is a
        log. Called with the lock held."""
        if not logged and not finished:
            return

        def visible():
            with self._news:
                for rid, n in durable.items():
                    r = self._requests.get(rid) or self._finished.get(rid)
                    if r is not None:
                        r.durable = max(r.durable, n)
                for r in finished:
                    r.finish_durable = True
                self._news.notify_all()

        if self._log is None:
            for rid, n in durable.items():
                r = self._requests.get(rid) or self._finished.get(rid)
                r.durable = max(r.durable, n)
            for r in finished:
                r.finish_durable = True
            self._news.notify_all()
            return
        if logged:
            self._log({"t": "toks", "items": logged}, None if finished else visible)
        for i, r in enumerate(finished):
            self._log({"t": "fin", "id": r.id, "reason": r.finish_reason, "error": r.error},
                      visible if i == len(finished) - 1 else None)

    def _replayed(self, r: Request, step: int, token_id: int, now: float) -> None:
        self.stats["replayed_tokens"] += 1
        replay = self.replay
        if replay is not None:
            replay.recomputed += 1
        if token_id != r.generated[step]:
            self.stats["replay_mismatches"] += 1
            if replay is not None:
                replay.mismatches += 1
            log.warning("%s: replayed step %d gave token %d, but %d was sent; keeping the "
                        "sent one", r.id, step, token_id, r.generated[step])
        if r.cursor == len(r.generated):
            self._caught_up(r, now)

    def _caught_up(self, r: Request, now: float) -> None:
        replay = self.replay
        if replay is None or r.id not in replay.pending:
            return
        replay.pending.discard(r.id)
        if not replay.pending:
            replay.caught_up_at = now
            log.info("epoch %d: replay caught up after %.3fs", replay.epoch,
                     now - replay.started_at)

    def _finish(self, r: Request, reason: str, error: str = "", publish=True) -> None:
        r.state = State.FINISHED
        r.finish_reason = reason
        r.error = error
        r.finished_at = self._clock()
        if self.replay is not None and r.id in self.replay.pending:
            self._caught_up(r, r.finished_at)   # nothing left to replay for it
        if r.group is not None and r.id in self._groups[r.group]:
            self._groups[r.group].remove(r.id)
        self._requests.pop(r.id, None)
        self._finished[r.id] = r
        self.stats["finished"] += 1
        if publish:
            self._publish([], {}, [r])

    def _admit(self, idle: list[int]) -> None:
        """Move waiting requests into idle groups, keeping group sizes balanced."""
        s = self.settings
        active = sum(len(g) for g in self._groups)
        if s.batching == "static" and active:
            return                     # the current batch runs to the end first
        target = max(1, math.ceil((active + len(self._waiting)) / s.microbatches))
        for g in sorted(idle, key=lambda g: len(self._groups[g])):
            budget = s.max_batch_tokens - len(self._groups[g])
            while self._waiting and len(self._groups[g]) < min(s.max_batch_requests, target):
                r = self._waiting[0]
                need = len(r.prompt_ids)
                if need > budget and self._groups[g]:
                    break  # an oversized prompt still gets a group of its own
                self._waiting.popleft()
                r.state, r.group = State.RUNNING, g
                r.cursor = len(r.generated)
                self._groups[g].append(r.id)
                budget -= need

    def _build(self, group: int) -> pb.ForwardBatch:
        slots, tokens, expected = [], [], {}
        for rid in self._groups[group]:
            r = self._requests[rid]
            n = r.cursor
            if r.prefill_replay:       # everything after the restore point in one pass
                end = len(r.prompt_ids) + n
                slot = pb.RequestSlot(request_id=rid, step=n, num_tokens=end - r.prefill_from,
                                      kv_length=r.prefill_from)
                tokens += (r.prompt_ids + r.generated)[r.prefill_from:end]
            elif n == 0:
                slot = pb.RequestSlot(request_id=rid, step=0, num_tokens=len(r.prompt_ids),
                                      kv_length=0)
                tokens += r.prompt_ids
            else:                      # during replay, generated[n - 1] was already sent
                slot = pb.RequestSlot(request_id=rid, step=n, num_tokens=1,
                                      kv_length=len(r.prompt_ids) + n - 1)
                tokens.append(r.generated[n - 1])
            slots.append(slot)
            expected[rid] = slot.step
        batch_id = next(self._batch_ids)
        msg = pb.ForwardBatch(epoch=self._epoch, batch_id=batch_id, slots=slots,
                              token_ids=tensor_codec.encode(np.asarray(tokens, dtype=np.int64)))
        now = self._clock()
        self._inflight[batch_id] = _InFlight(group, expected, now, now, msg)
        self._busy[group] = batch_id
        self.stats["batches"] += 1
        return msg

    def _due_retries(self) -> list[pb.ForwardBatch]:
        after = self.settings.retry_after_s
        if not after or not self._epoch:
            return []
        now = self._clock()
        out = []
        for b in self._inflight.values():
            if now - b.last_sent >= after * b.attempts and b.attempts <= MAX_RETRIES_PER_BATCH:
                b.attempts += 1
                b.last_sent = now
                self.stats["retries"] += 1
                out.append(b.msg)
        return out

    def _ready_batches(self) -> list[pb.ForwardBatch]:
        if not self._epoch:
            return []
        retries = self._due_retries()
        idle = [g for g, b in enumerate(self._busy) if b is None]
        if not idle:
            return retries
        if self._waiting:
            self._admit(idle)
        return retries + [self._build(g) for g in idle if self._groups[g]]

    def _loop(self) -> None:
        tick = min(0.5, self.settings.retry_after_s / 4) if self.settings.retry_after_s else 0.5
        while True:
            with self._cv:
                batches = self._ready_batches()
                while not batches and not self._stop:
                    self._cv.wait(timeout=tick)
                    batches = self._ready_batches()
                if self._stop:
                    return
            for batch in batches:
                if self._send(batch):
                    continue
                with self._cv:
                    current = batch.epoch == self._epoch and batch.batch_id in self._inflight
                    self.stats["send_failures"] += 1
                if current:
                    # The batch stays in flight (its group waits). The coordinator installs
                    # a new epoch, and the replay recomputes it; requests never fail here.
                    self._on_lost(f"first stage did not accept batch {batch.batch_id}")
