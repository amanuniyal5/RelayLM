import filecmp
import subprocess
import sys
from pathlib import Path

import pytest

from relaylm.rpc import relaylm_pb2 as pb

ROOT = Path(__file__).resolve().parents[1]

# Messages that travel along the pipeline and must be fenced by epoch.
PIPELINE_MESSAGES = [pb.ForwardBatch, pb.TokenResult, pb.Credit, pb.ReconfigureRequest,
                     pb.ReleaseRequest, pb.CheckpointKV]
# Messages (or entries) that identify one request's position.
PER_REQUEST = [pb.RequestSlot, pb.TokenOut, pb.CheckpointKV, pb.TokenEvent]


def fields(msg):
    return set(msg.DESCRIPTOR.fields_by_name)


@pytest.mark.parametrize("msg", PIPELINE_MESSAGES, ids=lambda m: m.__name__)
def test_pipeline_messages_carry_epoch(msg):
    assert "epoch" in fields(msg)


@pytest.mark.parametrize("msg", PER_REQUEST, ids=lambda m: m.__name__)
def test_request_entries_carry_id_and_step(msg):
    assert {"request_id", "step"} <= fields(msg)


def test_batches_carry_request_entries():
    assert fields(pb.ForwardBatch) >= {"slots", "batch_id"}
    assert fields(pb.TokenResult) >= {"tokens", "batch_id"}


def test_generated_code_is_up_to_date(tmp_path):
    subprocess.run(
        [sys.executable, "-m", "grpc_tools.protoc", "-I", str(ROOT / "proto"),
         f"--python_out={tmp_path}", f"--grpc_python_out={tmp_path}", f"--pyi_out={tmp_path}",
         str(ROOT / "proto/relaylm/rpc/relaylm.proto")],
        check=True,
    )
    for name in ("relaylm_pb2.py", "relaylm_pb2_grpc.py", "relaylm_pb2.pyi"):
        assert filecmp.cmp(tmp_path / "relaylm/rpc" / name, ROOT / "relaylm/rpc" / name,
                           shallow=False), f"{name} is stale: run scripts/gen_proto.sh"
