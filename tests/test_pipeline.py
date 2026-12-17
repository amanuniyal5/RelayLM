"""End to end in one process: coordinator + 3 stages over real gRPC, tiny model on CPU."""

import concurrent.futures as cf
import time

import grpc
import pytest

torch = pytest.importorskip("torch")

from relaylm.client import generate  # noqa: E402
from relaylm.coordinator.server import Coordinator  # noqa: E402
from relaylm.reference import greedy_generate as hf_generate  # noqa: E402
from relaylm.rpc import relaylm_pb2 as pb  # noqa: E402
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc  # noqa: E402
from relaylm.stage.server import Worker  # noqa: E402
from tests.conftest import make_config  # noqa: E402
from tests.tiny_model import TINY_EOS, load_hf  # noqa: E402

PROMPTS = [[5, 17, 42, 9, 77, 3], [1], [99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88],
           [10, 20, 30], [64, 65]]


def start_cluster(tiny_ckpt, microbatches=0, **kw):
    config = make_config(tiny_ckpt, heartbeat=0.1, lease=1.0, margin=0.3,
                         microbatches=microbatches, **kw)
    coordinator = Coordinator(config)
    coordinator.start()
    workers = [Worker(config, w.id, gpu_name="cpu") for w in config.workers]
    for w in workers:
        w.start()
    assert coordinator.ready.wait(timeout=10), "pipeline never configured"
    channel = grpc.insecure_channel(config.coordinator.address)
    return coordinator, workers, channel, pb_grpc.CoordinatorStub(channel)


def stop_cluster(coordinator, workers, channel):
    channel.close()
    for w in workers:
        w.stop(grace=0)
    coordinator.stop(grace=0)


@pytest.fixture(scope="module")
def hf(tiny_ckpt):
    return load_hf(tiny_ckpt)


@pytest.fixture(params=[1, 3], ids=["mb1", "mb3"])
def cluster(request, tiny_ckpt):
    parts = start_cluster(tiny_ckpt, microbatches=request.param)
    yield parts
    stop_cluster(*parts[:3])


def stage_models(workers):
    return [w.runtime.model for w in workers if w.runtime.model is not None]


def test_pipeline_matches_reference_one_at_a_time(cluster, hf):
    coordinator, workers, _, stub = cluster
    assert coordinator.membership.epoch == 1
    for p in PROMPTS:
        ref, ref_finish = hf_generate(hf, p, 16, {TINY_EOS})
        g = generate(stub, prompt_token_ids=p, max_new_tokens=16, timeout=30)
        assert g.token_ids == ref
        assert g.finish_reason == ref_finish
        assert g.ttft_s is not None and g.ttft_s <= g.latency_s


def test_concurrent_requests_all_complete_in_order(cluster, hf):
    _, workers, _, stub = cluster
    with cf.ThreadPoolExecutor(len(PROMPTS) * 2) as pool:
        futures = [pool.submit(generate, stub, prompt_token_ids=p, max_new_tokens=16,
                               timeout=60) for p in PROMPTS * 2]
        results = [f.result() for f in futures]
    for p, g in zip(PROMPTS * 2, results):
        assert g.finish_reason in ("eos", "length")
        # On CPU, batching doesn't change the numbers, so outputs still match.
        assert g.token_ids == hf_generate(hf, p, 16, {TINY_EOS})[0]
    # Every request's KV cache was released on every stage.
    deadline = time.time() + 3
    while any(len(m.cache) for m in stage_models(workers)) and time.time() < deadline:
        time.sleep(0.05)
    assert all(len(m.cache) == 0 for m in stage_models(workers))


def test_client_disconnect_cancels_request_after_the_grace_period(tiny_ckpt):
    coordinator, workers, channel, stub = start_cluster(
        tiny_ckpt, coordinator={"resume_grace_s": 0.3})
    try:
        call = stub.Submit(pb.SubmitRequest(client_request_id="r1", prompt_token_ids=[1, 2, 3],
                                            max_new_tokens=400))
        next(call)          # first token arrived
        call.cancel()
        deadline = time.time() + 5
        while coordinator.scheduler.stats["finished"] < 1 and time.time() < deadline:
            time.sleep(0.05)
        r = coordinator.scheduler.get("r1")
        assert r.finish_reason == "cancelled" and len(r.generated) < 400
    finally:
        stop_cluster(coordinator, workers, channel)


def test_dropped_stream_resumes_from_any_step(tiny_ckpt, hf):
    coordinator, workers, channel, stub = start_cluster(tiny_ckpt)
    try:
        prompt = PROMPTS[0]
        expected = hf_generate(hf, prompt, 40, {TINY_EOS})[0]
        call = stub.Submit(pb.SubmitRequest(client_request_id="r2", prompt_token_ids=prompt,
                                            max_new_tokens=40))
        first = [next(call).token_id for _ in range(5)]
        call.cancel()                                     # the client's connection drops
        resumed = list(stub.Submit(pb.SubmitRequest(client_request_id="r2",
                                                    resume_from_step=5)))
        assert [e.step for e in resumed if e.step] == list(range(6, 41))   # no gaps, no repeats
        assert first + [e.token_id for e in resumed if e.step] == expected
        assert resumed[-1].finished and resumed[-1].finish_reason == "length"
        again = list(stub.Submit(pb.SubmitRequest(client_request_id="r2", resume_from_step=38)))
        assert [e.token_id for e in again] == expected[38:]   # finished: replayed from history
        with pytest.raises(grpc.RpcError) as e:
            list(stub.Submit(pb.SubmitRequest(client_request_id="r2", prompt_token_ids=[9])))
        assert e.value.code() == grpc.StatusCode.ALREADY_EXISTS
        with pytest.raises(grpc.RpcError) as e:
            list(stub.Submit(pb.SubmitRequest(client_request_id="nope", resume_from_step=3)))
        assert e.value.code() == grpc.StatusCode.NOT_FOUND
    finally:
        stop_cluster(coordinator, workers, channel)


def test_stale_epoch_batch_is_refused(cluster):
    _, workers, _, _ = cluster
    ack = workers[0].runtime.forward(pb.ForwardBatch(epoch=0, batch_id=999))
    assert not ack.accepted and ack.current_epoch == 1


def test_client_streams_beyond_the_cap_are_refused(tiny_ckpt):
    """Each stream holds a server thread; past the cap a new one is refused instead of
    taking the threads heartbeats need."""
    coordinator, workers, channel, stub = start_cluster(
        tiny_ckpt, coordinator={"max_client_streams": 2, "resume_grace_s": 0.0})
    try:
        open_calls = []
        for rid in ("a", "b"):
            call = stub.Submit(pb.SubmitRequest(client_request_id=rid,
                                                prompt_token_ids=[1, 2, 3],
                                                max_new_tokens=400))
            next(call)                      # streaming: it holds its thread now
            open_calls.append(call)
        with pytest.raises(grpc.RpcError) as e:
            list(stub.Submit(pb.SubmitRequest(prompt_token_ids=[4], max_new_tokens=2)))
        assert e.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
        open_calls[0].cancel()              # frees its slot
        deadline = time.time() + 5
        while True:
            try:
                done = list(stub.Submit(pb.SubmitRequest(prompt_token_ids=[4],
                                                         max_new_tokens=2)))
                break
            except grpc.RpcError as err:
                assert err.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                assert time.time() < deadline, "the cancelled stream never freed its slot"
                time.sleep(0.05)
        assert done[-1].finished
        assert coordinator.recoveries == []  # heartbeats kept flowing throughout
    finally:
        stop_cluster(coordinator, workers, channel)


def test_control_thread_survives_a_failing_pass(tiny_ckpt, hf, monkeypatch):
    """Detection and recovery run on the control thread; an exception in one pass is
    logged and retried, not fatal."""
    coordinator, workers, channel, stub = start_cluster(tiny_ckpt)
    try:
        check, failures = coordinator._check_leases, iter(range(2))

        def flaky():
            if next(failures, None) is not None:
                raise TimeoutError("write-ahead log did not sync in time (simulated)")
            check()

        monkeypatch.setattr(coordinator, "_check_leases", flaky)
        deadline = time.time() + 5
        while coordinator.stats["control_errors"] < 2 and time.time() < deadline:
            time.sleep(0.05)
        assert coordinator.stats["control_errors"] == 2
        assert any(t.name == "control" and t.is_alive() for t in coordinator._threads)
        prompt = PROMPTS[0]
        out = list(stub.Submit(pb.SubmitRequest(prompt_token_ids=prompt, max_new_tokens=8)))
        assert [e.token_id for e in out if e.step] == hf_generate(hf, prompt, 8, {TINY_EOS})[0]
    finally:
        stop_cluster(coordinator, workers, channel)
