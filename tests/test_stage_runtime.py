"""A stage's Reconfigure and fencing rules, KV keeping and restoring, and checkpoints,
without networking."""

import time

import pytest

torch = pytest.importorskip("torch")

from relaylm import tensor_codec  # noqa: E402
from relaylm.model.qwen2 import Slot, StageModel  # noqa: E402
from relaylm.rpc import relaylm_pb2 as pb  # noqa: E402
from relaylm.stage.checkpoints import DiskStore, to_records  # noqa: E402
from relaylm.stage.runtime import StageRuntime  # noqa: E402


@pytest.fixture
def loader(tiny_ckpt):
    calls = []

    def load(a, b):
        calls.append((a, b))
        return StageModel.load(tiny_ckpt, a, b, "cpu")

    load.calls = calls
    return load


@pytest.fixture
def make_runtime():
    made = []

    def make(model=None, loader=None, worker_id="w", disk=None):
        rt = StageRuntime(worker_id, model, loader, disk=disk)
        rt.start()
        made.append(rt)
        return rt

    yield make
    for rt in made:
        rt.stop()


def reconf(epoch, layers=(0, 2), first=True, last=False, worker_id="w", keep=None, **kw):
    return pb.ReconfigureRequest(epoch=epoch, worker_id=worker_id, role="stage",
                                 layer_start=layers[0], layer_end=layers[1],
                                 is_first=first, is_last=last, next_hop="localhost:1",
                                 coordinator="localhost:2",
                                 keep=[pb.KVLength(request_id=r, kv_length=n)
                                       for r, n in (keep or {}).items()], **kw)


def fill(model, rid, prompt=3, decode=2):
    """Prefill `prompt` tokens, then `decode` single-token steps: KV of prompt + decode."""
    model.forward([Slot(rid, 0, prompt, 0)], token_ids=torch.arange(1, prompt + 1))
    for i in range(decode):
        model.forward([Slot(rid, i + 1, 1, prompt + i)], token_ids=torch.tensor([7 + i]))


def wait_until(predicate, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_epoch_must_strictly_increase(make_runtime, loader):
    rt = make_runtime(loader(0, 2))
    assert rt.reconfigure(reconf(2)).accepted and rt.epoch == 2
    assert not rt.reconfigure(reconf(2)).accepted
    assert not rt.reconfigure(reconf(1)).accepted
    assert rt.reconfigure(reconf(5)).accepted and rt.epoch == 5


def test_batches_of_other_epochs_are_refused(make_runtime, loader):
    rt = make_runtime(loader(0, 2))
    rt.reconfigure(reconf(3))
    for epoch in (1, 2, 4):
        ack = rt.forward(pb.ForwardBatch(epoch=epoch, batch_id=1))
        assert not ack.accepted and ack.current_epoch == 3
    assert rt.stats["stale_rejected"] == 3


def test_new_epoch_drops_the_kv_cache(make_runtime, loader):
    model = loader(0, 2)
    model.forward([Slot("a", 0, 3, 0)], token_ids=torch.tensor([1, 2, 3]))
    assert len(model.cache) == 1
    rt = make_runtime(model)
    assert rt.reconfigure(reconf(1)).accepted
    assert len(model.cache) == 0


def test_spare_loads_the_layers_it_is_given(make_runtime, loader):
    rt = make_runtime(None, loader)
    ack = rt.reconfigure(reconf(1, layers=(2, 4), first=False))
    assert ack.accepted and loader.calls == [(2, 4)]
    assert (rt.model.layer_start, rt.model.layer_end) == (2, 4)
    # Same range again: no reload. A different range: reload.
    rt.reconfigure(reconf(2, layers=(2, 4), first=False))
    rt.reconfigure(reconf(3, layers=(4, 6), first=False, last=True))
    assert loader.calls == [(2, 4), (4, 6)] and rt.model.is_last


def test_worker_without_loader_keeps_its_range(make_runtime, loader):
    rt = make_runtime(loader(0, 2))
    ack = rt.reconfigure(reconf(1, layers=(2, 4), first=False))
    assert not ack.accepted and "holds layers [0, 2)" in ack.reason
    assert not make_runtime(None).reconfigure(reconf(1)).accepted


def test_reconfigure_meant_for_another_worker_is_refused(make_runtime, loader):
    rt = make_runtime(loader(0, 2), worker_id="stage0")
    assert not rt.reconfigure(reconf(1, worker_id="stage1")).accepted


def test_fenced_worker_refuses_everything(make_runtime, loader):
    rt = make_runtime(loader(0, 2))
    rt.reconfigure(reconf(1))
    rt.fence()
    assert not rt.forward(pb.ForwardBatch(epoch=1, batch_id=1)).accepted
    assert not rt.reconfigure(reconf(7)).accepted


def test_batches_queued_before_a_reconfigure_are_skipped(make_runtime, loader):
    rt = make_runtime(loader(0, 2))
    rt.reconfigure(reconf(1))
    batch = pb.ForwardBatch(epoch=1, batch_id=1, slots=[pb.RequestSlot(
        request_id="a", step=0, num_tokens=2, kv_length=0)],
        token_ids=tensor_codec.encode(torch.tensor([1, 2])))
    rt._announced = 2                 # what reconfigure() does before it queues epoch 2
    rt._work.put(("forward", batch))  # an epoch-1 batch still in the queue
    deadline = time.time() + 2
    while rt.stats["stale_dropped"] == 0 and time.time() < deadline:
        time.sleep(0.01)
    assert rt.stats["stale_dropped"] == 1 and rt.stats["batches"] == 0
    assert not rt.forward(batch).accepted    # and new arrivals of epoch 1 are refused


def test_new_epoch_keeps_and_cuts_the_listed_requests(make_runtime, loader):
    model = loader(0, 2)
    fill(model, "a")
    fill(model, "b")
    before = model.cache.export("a", 0, 4)
    rt = make_runtime(model)
    assert rt.reconfigure(reconf(1, keep={"a": 4, "b": 0})).accepted
    assert model.cache.request_ids() == ["a"] and model.cache.length("a") == 4
    after = model.cache.export("a", 0, 4)
    assert all(torch.equal(x, y) for x, y in zip(before, after))


def test_keeping_more_than_held_is_refused(make_runtime, loader):
    model = loader(0, 2)
    fill(model, "a")                                       # 5 positions
    rt = make_runtime(model)
    ack = rt.reconfigure(reconf(1, keep={"a": 6}))
    assert not ack.accepted and ack.reason.startswith("kv:")
    assert model.cache.length("a") == 5                    # nothing changed


def test_standby_accepts_checkpoints_of_its_epoch_only(make_runtime, loader):
    rt = make_runtime(None, loader)
    assert rt.reconfigure(pb.ReconfigureRequest(epoch=3, worker_id="w", role="standby",
                                                run_id="r1")).accepted
    assert rt.epoch == 0 and rt.epoch_seen == 3
    keys = torch.randn(2, 2, 4, 8)

    def piece(start, end, epoch=3):
        return pb.CheckpointBatch(epoch=epoch, run_id="r1", pieces=[pb.CheckpointKV(
            request_id="a", layer_start=2, layer_end=4, token_start=start, token_end=end,
            keys=tensor_codec.encode(keys[:, :, start:end]),
            values=tensor_codec.encode(keys[:, :, start:end] + 1))])

    reply = rt.put_checkpoints(piece(0, 2))
    assert reply.accepted and [(h.request_id, h.kv_length) for h in reply.held] == [("a", 2)]
    stale = rt.put_checkpoints(piece(2, 4, epoch=2))       # an older epoch: refused
    assert not stale.accepted and stale.held[0].kv_length == 2
    gap = rt.put_checkpoints(piece(3, 4))                  # a hole: the sender must go back
    assert gap.accepted and gap.held[0].kv_length == 2
    listed = rt.list_checkpoints(pb.CheckpointQuery(layer_start=2, layer_end=4, run_id="r1"))
    assert [(h.request_id, h.kv_length) for h in listed.held] == [("a", 2)]
    assert not rt.forward(pb.ForwardBatch(epoch=3, batch_id=1)).accepted   # serves no layers


def test_promoted_standby_restores_kv_from_ram(make_runtime, loader):
    source = loader(2, 4)
    hidden = torch.randn(5, source.spec.hidden_size)
    source.forward([Slot("a", 0, 5, 0)], hidden=hidden)
    keys, values = source.cache.export("a", 0, 5)

    rt = make_runtime(None, loader)
    rt.reconfigure(pb.ReconfigureRequest(epoch=3, worker_id="w", role="standby", run_id="r1"))
    rt.ram.put((2, 4), "a", 0, to_records(keys, values))
    promote = reconf(4, layers=(2, 4), first=False, keep={"a": 4}, restore=True, run_id="r1")
    assert rt.reconfigure(promote).accepted
    k, v = rt.model.cache.export("a", 0, 4)
    assert torch.equal(k, keys[:, :, :4]) and torch.equal(v, values[:, :, :4])
    assert rt.stats["restored_tokens"] == 4
    too_much = reconf(5, layers=(2, 4), first=False, keep={"a": 6}, restore=True, run_id="r1")
    ack = rt.reconfigure(too_much)
    assert not ack.accepted and ack.reason.startswith("kv:")


def test_stage_checkpoints_every_kth_step_to_disk_and_restarts_from_it(make_runtime, loader,
                                                                       tmp_path):
    spec = loader(0, 2).spec
    disk = DiskStore(tmp_path, "w", spec.num_kv_heads, spec.head_dim)
    rt = make_runtime(loader(0, 2), disk=disk)
    assert rt.reconfigure(reconf(1, checkpoint_interval=2, checkpoint_local=True,
                                 run_id="r1")).accepted

    def step(n, tokens, kv_length):
        return pb.ForwardBatch(epoch=1, batch_id=n + 1, slots=[pb.RequestSlot(
            request_id="a", step=n, num_tokens=len(tokens), kv_length=kv_length)],
            token_ids=tensor_codec.encode(torch.tensor(tokens)))

    assert rt.forward(step(0, [1, 2, 3], 0)).accepted      # prefill: checkpoint [0, 3)
    for n in (1, 2, 3):                                    # step 2 checkpoints [3, 5)
        assert rt.forward(step(n, [7 + n], 2 + n)).accepted
    assert wait_until(lambda: rt.stats["batches"] == 4)
    assert wait_until(lambda: disk.list((0, 2), "r1") == {"a": 5})
    saved = rt.model.cache.export("a", 0, 5)

    fresh = DiskStore(tmp_path, "w", spec.num_kv_heads, spec.head_dim)   # restarted process
    restarted = make_runtime(loader(0, 2), disk=fresh)
    listed = restarted.list_checkpoints(pb.CheckpointQuery(layer_start=0, layer_end=2,
                                                           run_id="r1"))
    assert [(h.request_id, h.kv_length) for h in listed.held] == [("a", 5)]
    assert restarted.reconfigure(reconf(2, keep={"a": 5}, restore=True, checkpoint_interval=2,
                                        checkpoint_local=True, run_id="r1")).accepted
    got = restarted.model.cache.export("a", 0, 5)
    assert all(torch.equal(x, y) for x, y in zip(saved, got))


def test_release_drops_checkpoints(make_runtime, loader, tmp_path):
    spec = loader(0, 2).spec
    disk = DiskStore(tmp_path, "w", spec.num_kv_heads, spec.head_dim)
    rt = make_runtime(loader(0, 2), disk=disk)
    rt.reconfigure(reconf(1, checkpoint_interval=1, checkpoint_local=True, run_id="r1"))
    rt.forward(pb.ForwardBatch(epoch=1, batch_id=1, slots=[pb.RequestSlot(
        request_id="a", step=0, num_tokens=2, kv_length=0)],
        token_ids=tensor_codec.encode(torch.tensor([1, 2]))))
    assert wait_until(lambda: disk.list((0, 2), "r1") == {"a": 2})
    rt.ram.set_run("r1")
    rt.ram.put((4, 6), "a", 0, to_records(torch.zeros(2, 2, 1, 8), torch.zeros(2, 2, 1, 8)))
    rt.release(pb.ReleaseRequest(epoch=1, request_ids=["a"]))
    assert wait_until(lambda: disk.list((0, 2), "r1") == {} and rt.ram.list((4, 6)) == {})


def test_checkpoints_go_to_the_standby_in_bounded_calls(make_runtime, loader, monkeypatch):
    from relaylm.stage import runtime
    rt = make_runtime(loader(0, 2))
    small, big = torch.zeros(2, 2, 4, 8), torch.zeros(2, 2, 16, 8)    # 1 KB and 4 KB a piece
    pieces = [(f"r{i}", 1, 0, 4, small, small) for i in range(4)]
    pieces.insert(2, ("long", 0, 0, 16, big, big))
    monkeypatch.setattr(runtime, "CHECKPOINT_MESSAGE_BYTES", 2048)
    calls = []

    def call(ok):
        return lambda plan, group: calls.append([p[0] for p in group]) or ok

    monkeypatch.setattr(rt, "_send_checkpoint_call", call(True))
    rt._send_checkpoints(None, pieces)
    assert calls == [["r0", "r1"], ["long"], ["r2", "r3"]]   # in order; a big piece alone

    # After a failed call nothing more is sent, and the rest resend from their start.
    calls.clear()
    monkeypatch.setattr(rt, "_send_checkpoint_call", call(False))
    rt._send_checkpoints(None, pieces)
    assert calls == [["r0", "r1"]]
    assert {r: rt._resend.get(r) for r in ("long", "r2", "r3")} == {"long": 0, "r2": 0, "r3": 0}


def test_failed_forward_rolls_every_layer_back(make_runtime, loader):
    """A pass that fails after some layers appended KV must leave every layer at the
    batch's start, so the resend computes the same thing instead of seeing duplicate keys."""
    model = loader(0, 2)
    fill(model, "a")                                       # 5 positions in both layers
    rt = make_runtime(model)
    assert rt.reconfigure(reconf(1, keep={"a": 5})).accepted
    append, calls = model.cache.append, []

    def fail_on_second_layer(rid, layer, k, v):
        calls.append(layer)
        if layer == 1 and calls.count(1) == 1:
            raise RuntimeError("CUDA out of memory (simulated)")
        return append(rid, layer, k, v)

    model.cache.append = fail_on_second_layer
    batch = pb.ForwardBatch(epoch=1, batch_id=7, slots=[pb.RequestSlot(
        request_id="a", step=3, num_tokens=1, kv_length=5)],
        token_ids=tensor_codec.encode(torch.tensor([9])))
    rt._work.put(("forward", batch))
    assert wait_until(lambda: rt.stats["errors"] == 1)
    assert model.cache._seqs["a"].lengths == [5, 5]        # layer 0's append undone
    rt._work.put(("forward", batch))                       # the resend
    assert wait_until(lambda: rt.stats["batches"] == 1)
    assert model.cache._seqs["a"].lengths == [6, 6]


def test_compute_thread_survives_a_failing_reconfigure(make_runtime, loader, monkeypatch):
    rt = make_runtime(loader(0, 2))
    apply = rt._apply
    failures = iter([True])
    monkeypatch.setattr(rt, "_apply", lambda req: (_ for _ in ()).throw(RuntimeError("boom"))
                        if next(failures, False) else apply(req))
    ack = rt.reconfigure(reconf(1))
    assert not ack.accepted and "reconfigure failed" in ack.reason
    assert rt.reconfigure(reconf(2)).accepted and rt.epoch == 2   # the thread is alive


def test_reconfigure_gives_up_when_the_compute_thread_is_stuck(make_runtime, loader,
                                                                monkeypatch):
    rt = make_runtime(loader(0, 2))
    rt.reconfigure_timeout_s = 0.2
    apply = rt._apply
    monkeypatch.setattr(rt, "_apply", lambda req: (time.sleep(0.6), apply(req))[1])
    ack = rt.reconfigure(reconf(1))
    assert not ack.accepted and "timed out" in ack.reason
