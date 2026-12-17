"""Scheduler logic with a fake pipeline: batching, groups, dedup, finishing, cancellation,
and pause/resume with replay after a failure."""

import threading
import time

import pytest

from relaylm import tensor_codec
from relaylm.coordinator.scheduler import Request, Scheduler, SchedulerSettings, State
from relaylm.rpc import relaylm_pb2 as pb

EOS = 0


class FakePipeline:
    """Records batches; tests answer them by hand."""

    def __init__(self, accept=True):
        self.batches: list[pb.ForwardBatch] = []
        self.released: list[str] = []
        self.accept = accept
        self.cv = threading.Condition()

    def send(self, batch):
        with self.cv:
            self.batches.append(batch)
            self.cv.notify_all()
        return self.accept

    def release(self, ids):
        self.released += ids

    def wait_batches(self, n, timeout=2.0):
        with self.cv:
            assert self.cv.wait_for(lambda: len(self.batches) >= n, timeout), \
                f"expected {n} batches, got {len(self.batches)}"
            return self.batches[:n]


def make(microbatches=1, max_requests=8, max_tokens=4096, accept=True, replay="exact",
         on_lost=lambda reason: None, clock=time.monotonic, batching="continuous"):
    pipe = FakePipeline(accept)
    s = Scheduler(SchedulerSettings(microbatches, max_requests, max_tokens, 4, 1000, replay,
                                    batching=batching),
                  {EOS}, pipe.send, pipe.release, clock=clock, on_lost=on_lost)
    s.set_epoch(1)
    s.start()
    return s, pipe


def answer(s, batch, tokens: dict):
    return s.on_tokens(pb.TokenResult(
        epoch=batch.epoch, batch_id=batch.batch_id,
        tokens=[pb.TokenOut(request_id=sl.request_id, step=sl.step,
                            token_id=tokens[sl.request_id]) for sl in batch.slots]))


def events(req):
    """New events of a request since the last call (what a client stream would get)."""
    step, ended = getattr(req, "_drained", (0, False))
    if ended:
        return []
    evs, done = Scheduler.request_events(req, step)
    req._drained = (max([e.step for e in evs if e.step], default=step), done)
    return evs


@pytest.fixture
def stop_after():
    started = []
    yield started.append
    for s in started:
        s.stop()


def test_prefill_then_decode_slots(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5, 6, 7], max_new_tokens=3)
    s.submit(r)
    b1 = pipe.wait_batches(1)[0]
    assert [(x.step, x.num_tokens, x.kv_length) for x in b1.slots] == [(0, 3, 0)]
    assert tensor_codec.decode_numpy(b1.token_ids).tolist() == [5, 6, 7]
    answer(s, b1, {"a": 42})
    b2 = pipe.wait_batches(2)[1]
    assert [(x.step, x.num_tokens, x.kv_length) for x in b2.slots] == [(1, 1, 3)]
    assert tensor_codec.decode_numpy(b2.token_ids).tolist() == [42]


def test_finishes_at_max_new_tokens_and_releases(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5], max_new_tokens=2)
    s.submit(r)
    answer(s, pipe.wait_batches(1)[0], {"a": 9})
    answer(s, pipe.wait_batches(2)[1], {"a": 8})
    evs = events(r)
    assert [(e.step, e.token_id, e.finished) for e in evs] == [(1, 9, False), (2, 8, True)]
    assert evs[-1].finish_reason == "length"
    assert pipe.released == ["a"]


def test_eos_finishes(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5], max_new_tokens=10)
    s.submit(r)
    answer(s, pipe.wait_batches(1)[0], {"a": EOS})
    assert events(r)[-1].finish_reason == "eos"


def test_continuous_batching_admits_new_request_mid_flight(stop_after):
    s, pipe = make()
    stop_after(s)
    s.submit(Request("a", [1, 2], max_new_tokens=4))
    b1 = pipe.wait_batches(1)[0]
    s.submit(Request("b", [3, 4, 5], max_new_tokens=4))   # arrives while a is in flight
    time.sleep(0.05)
    assert len(pipe.batches) == 1                          # group busy: b waits
    answer(s, b1, {"a": 10})
    b2 = pipe.wait_batches(2)[1]
    assert [(x.request_id, x.step, x.num_tokens) for x in b2.slots] == [("a", 1, 1), ("b", 0, 3)]
    assert tensor_codec.decode_numpy(b2.token_ids).tolist() == [10, 3, 4, 5]


def test_static_batching_waits_for_the_whole_batch(stop_after):
    s, pipe = make(batching="static")
    stop_after(s)
    a, b = Request("a", [1], max_new_tokens=1), Request("b", [2], max_new_tokens=3)
    s.submit(a)
    s.submit(b)
    first = pipe.wait_batches(1)[0]
    assert [x.request_id for x in first.slots] == ["a", "b"]
    s.submit(Request("c", [3], max_new_tokens=2))           # arrives mid-batch
    answer(s, first, {"a": 5, "b": 5})                     # a finishes, b goes on
    second = pipe.wait_batches(2)[1]
    assert [x.request_id for x in second.slots] == ["b"]   # c waits: static batching
    answer(s, second, {"b": 6})
    answer(s, pipe.wait_batches(3)[2], {"b": 7})           # b finishes
    assert [x.request_id for x in pipe.wait_batches(4)[3].slots] == ["c"]


def test_requests_spread_over_groups(stop_after):
    s, pipe = make(microbatches=3)
    stop_after(s)
    for i in range(6):
        s.submit(Request(f"r{i}", [i + 1], max_new_tokens=4))
    batches = pipe.wait_batches(3)
    sizes = sorted(len(b.slots) for b in batches)
    assert sum(sizes) >= 3 and max(sizes) <= 2 + 1


def test_duplicate_and_stale_results_are_ignored(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5], max_new_tokens=5)
    s.submit(r)
    b1 = pipe.wait_batches(1)[0]
    assert answer(s, b1, {"a": 9}).accepted
    assert not answer(s, b1, {"a": 9}).accepted            # same batch again
    stale = pb.TokenResult(epoch=0, batch_id=b1.batch_id)
    assert not s.on_tokens(stale).accepted
    assert [e.token_id for e in events(r)] == [9]          # delivered exactly once


def test_cancel_waiting_and_running(stop_after):
    s, pipe = make(max_requests=1)
    stop_after(s)
    a, b = Request("a", [1], max_new_tokens=5), Request("b", [2], max_new_tokens=5)
    s.submit(a)
    b1 = pipe.wait_batches(1)[0]
    s.submit(b)
    s.cancel("b")                                          # still waiting
    assert events(b)[-1].finish_reason == "cancelled"
    s.cancel("a")                                          # in flight: finishes on return
    answer(s, b1, {"a": 7})
    assert events(a)[-1].finish_reason == "cancelled"
    assert pipe.released == ["a"]


def test_refused_batch_asks_for_recovery_and_request_keeps_running(stop_after):
    lost = threading.Event()
    s, pipe = make(accept=False, on_lost=lambda reason: lost.set())
    stop_after(s)
    r = Request("a", [1], max_new_tokens=3)
    s.submit(r)
    pipe.wait_batches(1)
    assert lost.wait(2)
    time.sleep(0.05)
    assert events(r) == [] and r.state.value == "running"
    assert len(pipe.batches) == 1          # the group waits for the recovery


def tokens_of(batch):
    return tensor_codec.decode_numpy(batch.token_ids).tolist()


def slots_of(batch):
    return [(x.step, x.num_tokens, x.kv_length) for x in batch.slots]


def test_pause_fences_old_epoch_and_resume_replays_exactly(stop_after):
    s, pipe = make(max_requests=8)
    stop_after(s)
    r = Request("a", [5, 6], max_new_tokens=6)
    s.submit(r)
    answer(s, pipe.wait_batches(1)[0], {"a": 9})
    answer(s, pipe.wait_batches(2)[1], {"a": 8})
    lost = pipe.wait_batches(3)[2]                        # step 2 in flight when a stage dies

    s.pause()
    assert not answer(s, lost, {"a": 7}).accepted         # old epoch is fenced
    time.sleep(0.05)
    assert len(pipe.batches) == 3                         # nothing sent while paused

    replay = s.resume(2)
    assert (replay.requests, replay.tokens, replay.caught_up_at) == (1, 2, None)
    p0 = pipe.wait_batches(4)[3]                          # prompt again, same shapes as before
    assert p0.epoch == 2 and slots_of(p0) == [(0, 2, 0)] and tokens_of(p0) == [5, 6]
    assert answer(s, p0, {"a": 9}).accepted
    p1 = pipe.wait_batches(5)[4]                          # feeds back the token already sent
    assert slots_of(p1) == [(1, 1, 2)] and tokens_of(p1) == [9]
    answer(s, p1, {"a": 8})
    assert replay.caught_up_at is not None and replay.mismatches == 0
    p2 = pipe.wait_batches(6)[5]                          # back where it was
    assert slots_of(p2) == [(2, 1, 3)] and tokens_of(p2) == [8]
    answer(s, p2, {"a": 7})

    evs = events(r)
    assert [(e.step, e.token_id) for e in evs] == [(1, 9), (2, 8), (3, 7)]   # once, in order
    assert s.stats["replayed_tokens"] == 2 and s.stats["stale_rejected"] == 1


def test_replay_mismatch_is_counted_and_sent_token_kept(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5], max_new_tokens=6)
    s.submit(r)
    answer(s, pipe.wait_batches(1)[0], {"a": 9})
    pipe.wait_batches(2)
    s.pause()
    replay = s.resume(2)
    answer(s, pipe.wait_batches(3)[2], {"a": 4})          # recomputed step 0 differs
    nxt = pipe.wait_batches(4)[3]
    assert tokens_of(nxt) == [9]                          # the client's token is what counts
    assert replay.mismatches == 1 and s.stats["replay_mismatches"] == 1
    assert [e.token_id for e in events(r)] == [9]


def test_prefill_replay_recomputes_everything_in_one_iteration(stop_after):
    s, pipe = make(replay="prefill")
    stop_after(s)
    r = Request("a", [5, 6], max_new_tokens=6)
    s.submit(r)
    answer(s, pipe.wait_batches(1)[0], {"a": 9})
    answer(s, pipe.wait_batches(2)[1], {"a": 8})
    pipe.wait_batches(3)
    s.pause()
    replay = s.resume(2)
    b = pipe.wait_batches(4)[3]
    assert slots_of(b) == [(2, 4, 0)] and tokens_of(b) == [5, 6, 9, 8]
    answer(s, b, {"a": 7})                                # a new token, sent to the client
    assert replay.caught_up_at is not None
    assert slots_of(pipe.wait_batches(5)[4]) == [(3, 1, 4)]
    assert [e.token_id for e in events(r)] == [9, 8, 7]


def generate_steps(s, pipe, r, tokens):
    """Answer the request's first len(tokens) iterations; returns the batch now in flight."""
    for i, t in enumerate(tokens):
        answer(s, pipe.wait_batches(i + 1)[i], {r.id: t})
    return pipe.wait_batches(len(tokens) + 1)[len(tokens)]


def test_resume_from_a_restore_point_replays_only_the_rest(stop_after):
    s, pipe = make(max_requests=8)
    stop_after(s)
    r = Request("a", [5, 6], max_new_tokens=10)
    s.submit(r)
    generate_steps(s, pipe, r, [9, 8, 7, 6, 5])             # 5 tokens; step 5 in flight
    assert s.restore_bounds() == {"a": (2, 6)}              # prompt + 5 - 1
    s.pause()
    replay = s.resume(2, {"a": 4})                          # KV of prompt + 2 steps kept
    assert (replay.tokens, replay.kept) == (2, 4)           # steps 3 and 4 recomputed
    b = pipe.wait_batches(7)[6]
    assert slots_of(b) == [(3, 1, 4)] and tokens_of(b) == [7]
    answer(s, b, {"a": 6})
    b = pipe.wait_batches(8)[7]
    assert slots_of(b) == [(4, 1, 5)] and tokens_of(b) == [6]
    answer(s, b, {"a": 5})
    assert replay.caught_up_at is not None and replay.mismatches == 0
    b = pipe.wait_batches(9)[8]
    assert slots_of(b) == [(5, 1, 6)] and tokens_of(b) == [5]   # back where it was
    assert [e.token_id for e in events(r)] == [9, 8, 7, 6, 5]   # nothing sent twice


def test_restore_bound_follows_what_stages_applied_during_a_replay(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5, 6], max_new_tokens=10)
    s.submit(r)
    generate_steps(s, pipe, r, [9, 8, 7, 6])               # 4 tokens
    s.pause()
    s.resume(2, {"a": 3})                                   # replay steps 2 and 3
    assert s.restore_bounds() == {"a": (2, 3)}              # stages hold 3, not 2 + 4 - 1
    answer(s, pipe.wait_batches(6)[5], {"a": 7})            # step 2 replayed
    assert s.restore_bounds() == {"a": (2, 4)}
    answer(s, pipe.wait_batches(7)[6], {"a": 6})            # step 3: caught up
    assert s.restore_bounds() == {"a": (2, 5)}


def test_latest_possible_restore_point_needs_no_replay(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5, 6], max_new_tokens=10)
    s.submit(r)
    generate_steps(s, pipe, r, [9, 8, 7])
    s.pause()
    replay = s.resume(2, {"a": 4})                          # prompt + 3 - 1: all but the last
    assert replay.tokens == 0 and replay.caught_up_at is not None
    assert slots_of(pipe.wait_batches(5)[4]) == [(3, 1, 4)]  # the next new step


def test_impossible_restore_point_means_from_the_prompt(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5, 6], max_new_tokens=10)
    s.submit(r)
    generate_steps(s, pipe, r, [9, 8])
    s.pause()
    replay = s.resume(2, {"a": 4})                          # step 3 would need token 3
    assert replay.tokens == 2 and replay.kept == 0
    assert slots_of(pipe.wait_batches(4)[3]) == [(0, 2, 0)]


def test_prefill_replay_from_a_restore_point(stop_after):
    s, pipe = make(replay="prefill")
    stop_after(s)
    r = Request("a", [5, 6], max_new_tokens=10)
    s.submit(r)
    generate_steps(s, pipe, r, [9, 8, 7, 6])
    s.pause()
    s.resume(2, {"a": 3})                                   # KV of prompt + step 1
    b = pipe.wait_batches(6)[5]
    assert slots_of(b) == [(4, 3, 3)] and tokens_of(b) == [8, 7, 6]
    answer(s, b, {"a": 5})
    assert [e.token_id for e in events(r)] == [9, 8, 7, 6, 5]


def test_request_without_tokens_just_prefills_again(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5], max_new_tokens=3)
    s.submit(r)
    pipe.wait_batches(1)
    s.pause()
    replay = s.resume(2)
    assert replay.requests == 1 and replay.tokens == 0 and replay.caught_up_at is not None
    answer(s, pipe.wait_batches(2)[1], {"a": 9})
    assert [e.token_id for e in events(r)] == [9]


def test_cancel_while_paused_finishes_at_once(stop_after):
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5], max_new_tokens=5)
    s.submit(r)
    pipe.wait_batches(1)
    s.pause()
    s.cancel("a")
    assert events(r)[-1].finish_reason == "cancelled"
    assert s.resume(2).requests == 0


def test_resume_needs_a_newer_epoch(stop_after):
    s, _ = make()
    stop_after(s)
    with pytest.raises(ValueError):
        s.resume(1)


def test_resume_without_pause_forgets_old_batches(stop_after):
    # A failure declared between "recovery done" and resume() used to leave the scheduler
    # running; the next resume must not keep waiting for batches of the old epoch.
    s, pipe = make()
    stop_after(s)
    r = Request("a", [5, 6], max_new_tokens=4)
    s.submit(r)
    old = pipe.wait_batches(1)[0]
    s.resume(2)                                           # no pause() before it
    assert s.oldest_inflight_age() < 1.0
    again = pipe.wait_batches(2)[1]                       # rebuilt at once, not after a timeout
    assert again.epoch == 2 and slots_of(again) == [(0, 2, 0)]
    assert not answer(s, old, {"a": 9}).accepted


def test_oldest_inflight_age_uses_the_clock(stop_after):
    now = [100.0]
    s, pipe = make(clock=lambda: now[0])
    stop_after(s)
    assert s.oldest_inflight_age() == 0
    s.submit(Request("a", [5], max_new_tokens=3))
    pipe.wait_batches(1)
    now[0] = 107.5
    assert s.oldest_inflight_age() == 7.5
    s.pause()
    assert s.oldest_inflight_age() == 0


def test_rejects_too_long_and_duplicate(stop_after):
    s, pipe = make()
    stop_after(s)
    with pytest.raises(ValueError):
        s.submit(Request("x", list(range(999)), max_new_tokens=10))
    s.submit(Request("a", [1], max_new_tokens=3))
    with pytest.raises(KeyError):
        s.submit(Request("a", [1], max_new_tokens=3))


def test_nothing_sent_before_pipeline_configured():
    pipe = FakePipeline()
    s = Scheduler(SchedulerSettings(1, 8, 4096, 4, 1000), {EOS}, pipe.send, pipe.release)
    s.start()
    try:
        s.submit(Request("a", [1], max_new_tokens=3))
        time.sleep(0.1)
        assert pipe.batches == []
        s.set_epoch(1)
        assert pipe.wait_batches(1)[0].epoch == 1
    finally:
        s.stop()


def test_restart_finishes_requests_whose_fin_record_was_lost():
    """A crash between a request's last "toks" record and its "fin" record: on restart
    it must end where it ended, not generate past EOS or max_new_tokens."""
    pipe = FakePipeline()
    s = Scheduler(SchedulerSettings(2, 8, 4096, 4, 1000), {EOS}, pipe.send, pipe.release)
    ended_eos = Request("eos", [1], max_new_tokens=10, generated=[5, 6, EOS])
    ended_len = Request("len", [1], max_new_tokens=3, generated=[5, 6, 7])
    midway = Request("mid", [1], max_new_tokens=10, generated=[5, 6])
    s.restore_requests([ended_eos, ended_len, midway], [])
    for r, reason in ((ended_eos, "eos"), (ended_len, "length")):
        assert s.get(r.id).state is State.FINISHED
        evs = events(r)
        assert [e.token_id for e in evs] == r.generated
        assert evs[-1].finished and evs[-1].finish_reason == reason
    assert s.get("mid").state is State.RUNNING and midway.cursor == 2
    assert not events(midway)[-1].finished
