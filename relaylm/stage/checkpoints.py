"""KV checkpoints: what strategies B and C restore a replacement stage's cache from.

A checkpoint of one request on one layer range is a prefix of its KV cache: positions
[0, n) of every layer in the range. Stages send it in pieces [start, end) every k steps.
A piece is stored only if it continues or overlaps what is held (start <= held); an
overlapping piece replaces the tail, because after a recovery the tail is recomputed.
So what is held is always a prefix, and the sender learns from the reply where to go on.

Positions are stored as records of [layers, 2, kv_heads, head_dim] (keys then values),
so cutting a checkpoint short is one slice or one file truncate.

RamStore keeps prefixes in host RAM (pinned on a GPU machine): the standby, strategy C.
DiskStore keeps them in files on node-local disk: each stage's own, strategy B. Written
data outlives the process (kill -9 loses nothing already written, only a machine crash
would), so a stage restarted on the same machine can restore its cache. Writes go in
position order, so after a crash a file holds a prefix of whole records plus at most one
torn record, which is ignored.
"""

from __future__ import annotations

import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Layers = tuple[int, int]


def to_records(keys, values):
    """[layers, kv_heads, n, head_dim] keys and values -> [n, layers, 2, kv_heads, head_dim]."""
    import torch

    return torch.stack([keys, values], dim=1).permute(3, 0, 1, 2, 4)


def from_records(records):
    """[n, layers, 2, kv_heads, head_dim] -> keys, values of [layers, kv_heads, n, head_dim]."""
    kv = records.permute(1, 2, 3, 0, 4)
    return kv[:, 0], kv[:, 1]


@dataclass
class _Entry:
    buf: object          # torch tensor [capacity, layers, 2, kv_heads, head_dim]
    length: int = 0


class RamStore:
    """Checkpoint prefixes in host RAM, keyed by (layer range, request id)."""

    def __init__(self, pin: bool = False):
        self.pin = pin
        self.run_id = ""
        self._lock = threading.Lock()
        self._entries: dict[tuple[Layers, str], _Entry] = {}

    def set_run(self, run_id: str) -> None:
        with self._lock:
            if run_id != self.run_id:
                self._entries.clear()
                self.run_id = run_id

    def put(self, layers: Layers, request_id: str, start: int, records) -> int:
        """Store records for positions [start, start + n) if that continues the prefix.
        Returns the positions held afterwards."""
        import torch

        n = records.shape[0]
        with self._lock:
            e = self._entries.get((layers, request_id))
            held = e.length if e else 0
            if start > held:
                return held                     # a gap: the sender has to go back
            end = start + n
            if e is None or e.buf.shape[0] < end or e.buf.shape[1:] != records.shape[1:]:
                cap = max(64, e.buf.shape[0] if e else 0)
                while cap < end:
                    cap *= 2
                buf = torch.empty((cap, *records.shape[1:]), dtype=records.dtype,
                                  pin_memory=self.pin)
                if e is not None and start and e.buf.shape[1:] == records.shape[1:]:
                    buf[:start] = e.buf[:start]
                e = self._entries[(layers, request_id)] = _Entry(buf)
            e.buf[start:end] = records
            e.length = end
            return end

    def held(self, layers: Layers, request_id: str) -> int:
        with self._lock:
            e = self._entries.get((layers, request_id))
            return e.length if e else 0

    def list(self, layers: Layers) -> dict[str, int]:
        with self._lock:
            return {rid: e.length for (lr, rid), e in self._entries.items()
                    if lr == layers and e.length}

    def read(self, layers: Layers, request_id: str, n: int):
        """Records for positions [0, n), or None if fewer are held."""
        with self._lock:
            e = self._entries.get((layers, request_id))
            if e is None or e.length < n:
                return None
            return e.buf[:n].clone()

    def drop(self, request_ids) -> None:
        ids = set(request_ids)
        with self._lock:
            for key in [k for k in self._entries if k[1] in ids]:
                del self._entries[key]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def bytes_used(self) -> int:
        with self._lock:
            return sum(e.buf.numel() * e.buf.element_size() for e in self._entries.values())


class DiskStore:
    """Checkpoint prefixes in files under <root>/<worker id>/<run id>/."""

    def __init__(self, root: str | Path, worker_id: str, kv_heads: int, head_dim: int):
        self.base = Path(root) / worker_id
        self.kv_heads, self.head_dim = kv_heads, head_dim
        self.run_id = ""
        self._lock = threading.Lock()

    def _record_bytes(self, layers: Layers) -> int:
        return (layers[1] - layers[0]) * 2 * self.kv_heads * self.head_dim * 4

    def _path(self, run_id: str, layers: Layers, request_id: str) -> Path:
        return self.base / run_id / f"{layers[0]}-{layers[1]}.{request_id.encode().hex()}.kv"

    def set_run(self, run_id: str) -> None:
        """Write under this run from now on; other runs' checkpoints are deleted."""
        with self._lock:
            if run_id == self.run_id:
                return
            self.run_id = run_id
            (self.base / run_id).mkdir(parents=True, exist_ok=True)
            for other in self.base.iterdir():
                if other.name != run_id:
                    shutil.rmtree(other, ignore_errors=True)

    def put(self, layers: Layers, request_id: str, start: int, records) -> int:
        rec = self._record_bytes(layers)
        data = records.detach().contiguous().cpu().numpy().astype(np.float32, copy=False)
        if data[0].nbytes != rec:
            raise ValueError(f"record of {data[0].nbytes} bytes, expected {rec}")
        with self._lock:
            path = self._path(self.run_id, layers, request_id)
            held = path.stat().st_size // rec if path.exists() else 0
            if start > held:
                return held
            with open(path, "r+b" if path.exists() else "wb") as f:
                f.truncate(start * rec)
                f.seek(start * rec)
                f.write(data.tobytes())
            return start + data.shape[0]

    def list(self, layers: Layers, run_id: str) -> dict[str, int]:
        rec = self._record_bytes(layers)
        prefix = f"{layers[0]}-{layers[1]}."
        out = {}
        run_dir = self.base / run_id
        if not run_id or not run_dir.is_dir():
            return out
        for path in run_dir.iterdir():
            name = path.name
            if name.startswith(prefix) and name.endswith(".kv"):
                try:
                    n = path.stat().st_size // rec
                except FileNotFoundError:       # released meanwhile
                    continue
                if n:
                    out[bytes.fromhex(name[len(prefix):-3]).decode()] = n
        return out

    def read(self, layers: Layers, request_id: str, n: int, run_id: str):
        import torch

        path = self._path(run_id, layers, request_id)
        rec = self._record_bytes(layers)
        try:
            if path.stat().st_size // rec < n:
                return None
            flat = np.fromfile(path, dtype=np.float32, count=n * rec // 4)
        except FileNotFoundError:
            return None
        if flat.size < n * rec // 4:
            return None
        return torch.from_numpy(flat).reshape(
            n, layers[1] - layers[0], 2, self.kv_heads, self.head_dim)

    def drop(self, request_ids) -> None:
        """Delete these requests' checkpoints in the current run."""
        suffixes = {f".{rid.encode().hex()}.kv" for rid in request_ids}
        run_dir = self.base / self.run_id
        if not self.run_id or not run_dir.is_dir():
            return
        with self._lock:
            for path in run_dir.iterdir():
                if any(path.name.endswith(s) for s in suffixes):
                    try:
                        os.unlink(path)
                    except FileNotFoundError:
                        pass

    def retain(self, request_ids) -> None:
        """Delete every checkpoint in the current run except these requests'."""
        keep = {f".{rid.encode().hex()}.kv" for rid in request_ids}
        run_dir = self.base / self.run_id
        if not self.run_id or not run_dir.is_dir():
            return
        with self._lock:
            for path in run_dir.iterdir():
                if not any(path.name.endswith(s) for s in keep):
                    try:
                        os.unlink(path)
                    except FileNotFoundError:
                        pass
