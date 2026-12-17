"""Coordinator and workers in one process, talking real gRPC over localhost."""

import time

import grpc
import pytest

from relaylm.coordinator.server import Coordinator
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc
from relaylm.stage.server import Worker


def wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def cluster(fast_config):
    coordinator = Coordinator(fast_config)
    coordinator.start()
    workers = {w.id: Worker(fast_config, w.id, gpu_name="test-gpu", load_model=False)
               for w in fast_config.workers}
    for w in workers.values():
        w.start()
    channel = grpc.insecure_channel(fast_config.coordinator.address)
    stub = pb_grpc.CoordinatorStub(channel)
    yield coordinator, workers, stub
    channel.close()
    for w in workers.values():
        try:
            w.stop(grace=0)
        except RuntimeError:
            pass  # already stopped by the test
    coordinator.stop(grace=0)


def states(stub):
    return {w.worker_id: w.state for w in stub.Status(pb.StatusRequest()).workers}


def test_all_workers_register(cluster):
    _, workers, stub = cluster
    assert wait_for(lambda: all(w.heartbeater.registered.is_set() for w in workers.values()))
    status = stub.Status(pb.StatusRequest())
    assert status.epoch == 0
    assert {w.worker_id: w.role for w in status.workers} == {
        "stage0": "stage", "stage1": "stage", "stage2": "stage", "standby": "standby"}
    assert all(w.state == "alive" and w.gpu_name == "test-gpu" for w in status.workers)


def test_stopped_worker_is_declared_failed(cluster):
    _, workers, stub = cluster
    assert wait_for(lambda: len(states(stub)) == 4)
    workers["stage1"].stop(grace=0)
    assert wait_for(lambda: states(stub)["stage1"] == "failed")
    others = {k: v for k, v in states(stub).items() if k != "stage1"}
    assert set(others.values()) == {"alive"}


def test_pipeline_not_configured_without_models(cluster):
    # Workers without a model refuse Reconfigure, so the epoch stays at 0.
    coordinator, workers, stub = cluster
    assert wait_for(lambda: all(w.heartbeater.registered.is_set() for w in workers.values()))
    time.sleep(0.2)
    assert stub.Status(pb.StatusRequest()).epoch == 0
    assert not coordinator.ready.is_set()


def test_unimplemented_rpcs_say_why(cluster):
    _, _, stub = cluster
    with pytest.raises(grpc.RpcError) as err:
        stub.GrantCredit(pb.Credit())
    assert err.value.code() is grpc.StatusCode.UNIMPLEMENTED
    assert "tier-3" in err.value.details()
