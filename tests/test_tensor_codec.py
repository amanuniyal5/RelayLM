import numpy as np
import pytest

from relaylm import tensor_codec as codec
from relaylm.rpc import relaylm_pb2 as pb

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("dtype", ["float32", "float16", "int64", "int32", "uint8", "bool"])
def test_numpy_round_trip(dtype):
    arr = (np.arange(24) % 5).astype(dtype).reshape(2, 3, 4)
    out = codec.decode_numpy(codec.encode(arr))
    assert out.dtype == arr.dtype and out.shape == arr.shape
    assert np.array_equal(out, arr)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64])
def test_torch_round_trip_is_bit_exact(dtype):
    t = torch.randn(3, 5, generator=torch.Generator().manual_seed(0)).to(dtype)
    msg = codec.encode(t)
    assert msg.dtype == str(dtype).removeprefix("torch.")
    assert list(msg.shape) == [3, 5]
    out = codec.decode_torch(msg)
    assert out.dtype == dtype
    assert torch.equal(out.view(torch.uint8), t.view(torch.uint8))  # same bits, not just close


def test_hidden_state_size_matches_scope_estimate():
    # A decode batch of 32 for Qwen2.5-1.5B: 32 x 1536 fp32 = 196,608 bytes (~200 KB).
    msg = codec.encode(torch.zeros(32, 1536))
    assert len(msg.data) == 196_608


def test_non_contiguous_tensor():
    t = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
    assert torch.equal(codec.decode_torch(codec.encode(t)), t)


def test_scalar_and_empty():
    assert codec.decode_torch(codec.encode(torch.tensor(3.5))).item() == 3.5
    empty = codec.decode_torch(codec.encode(torch.zeros(0, 4)))
    assert empty.shape == (0, 4)


def test_wrong_payload_size_rejected():
    with pytest.raises(ValueError):
        codec.decode_numpy(pb.Tensor(dtype="float32", shape=[2, 2], data=b"\x00" * 12))


def test_unknown_dtype_rejected():
    with pytest.raises(ValueError):
        codec.decode_numpy(pb.Tensor(dtype="complex64", shape=[1], data=b"\x00" * 8))


def test_bfloat16_needs_torch_decoder():
    msg = codec.encode(torch.ones(2, dtype=torch.bfloat16))
    with pytest.raises(TypeError):
        codec.decode_numpy(msg)
