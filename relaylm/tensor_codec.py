"""Tensors on the wire: raw little-endian bytes plus a dtype name and shape.

Works with numpy arrays and torch tensors. torch is imported only when a torch tensor is
encoded or decode_torch is called, so control-plane processes don't need it.
"""

from __future__ import annotations

import math
import sys

import numpy as np

from relaylm.rpc import relaylm_pb2 as pb

if sys.byteorder != "little":  # raw bytes are sent as-is
    raise RuntimeError("RelayLM assumes a little-endian host")

_ITEMSIZE = {
    "float32": 4, "float16": 2, "bfloat16": 2,
    "int64": 8, "int32": 4, "uint8": 1, "bool": 1,
}
# bfloat16 has no numpy type: it travels as raw 2-byte words and decodes only to torch.
_NUMPY_DTYPES = {name: np.dtype(name) for name in _ITEMSIZE if name != "bfloat16"}


def encode(tensor) -> pb.Tensor:
    if isinstance(tensor, np.ndarray):
        return _encode_numpy(tensor)
    if type(tensor).__module__.startswith("torch"):
        return _encode_torch(tensor)
    raise TypeError(f"cannot encode {type(tensor).__name__}")


def _encode_numpy(arr: np.ndarray) -> pb.Tensor:
    name = arr.dtype.name
    if name not in _NUMPY_DTYPES:
        raise TypeError(f"unsupported dtype {name}")
    arr = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<"))
    return pb.Tensor(dtype=name, shape=list(arr.shape), data=arr.tobytes())


def _encode_torch(t) -> pb.Tensor:
    import torch

    t = t.detach().contiguous().cpu()
    name = str(t.dtype).removeprefix("torch.")
    if name not in _ITEMSIZE:
        raise TypeError(f"unsupported dtype {name}")
    raw = t.view(torch.int16) if name == "bfloat16" else t
    return pb.Tensor(dtype=name, shape=list(t.shape), data=raw.numpy().tobytes())


def _check(msg: pb.Tensor) -> tuple[int, ...]:
    if msg.dtype not in _ITEMSIZE:
        raise ValueError(f"unknown dtype {msg.dtype!r}")
    shape = tuple(msg.shape)
    expected = math.prod(shape) * _ITEMSIZE[msg.dtype]
    if len(msg.data) != expected:
        raise ValueError(
            f"tensor payload is {len(msg.data)} bytes, expected {expected} "
            f"for {msg.dtype}{list(shape)}"
        )
    return shape


def decode_numpy(msg: pb.Tensor) -> np.ndarray:
    shape = _check(msg)
    if msg.dtype == "bfloat16":
        raise TypeError("bfloat16 needs torch; use decode_torch")
    return np.frombuffer(msg.data, dtype=_NUMPY_DTYPES[msg.dtype]).reshape(shape)


def decode_torch(msg: pb.Tensor, device=None):
    import torch

    shape = _check(msg)
    if not msg.data:
        dtype = getattr(torch, msg.dtype)
        return torch.empty(shape, dtype=dtype, device=device)
    if msg.dtype == "bfloat16":
        t = torch.frombuffer(bytearray(msg.data), dtype=torch.int16).view(torch.bfloat16)
    else:
        t = torch.frombuffer(bytearray(msg.data), dtype=getattr(torch, msg.dtype))
    t = t.reshape(shape)
    return t.to(device) if device is not None else t
