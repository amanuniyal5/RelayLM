"""Per-request key/value cache for the layers one stage owns.

Each request has, per local layer, a key buffer and a value buffer shaped
[1, kv_heads, capacity, head_dim]. Buffers grow by doubling. append() returns views of the
filled part, which hold the same values as Hugging Face's concatenated DynamicCache.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class _Sequence:
    keys: list = field(default_factory=list)
    values: list = field(default_factory=list)
    lengths: list = field(default_factory=list)


class KVCache:
    def __init__(self, num_layers: int, kv_heads: int, head_dim: int, device, dtype,
                 initial_capacity: int = 64):
        self.num_layers = num_layers
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.initial_capacity = initial_capacity
        self._seqs: dict[str, _Sequence] = {}

    def __contains__(self, request_id: str) -> bool:
        return request_id in self._seqs

    def __len__(self) -> int:
        return len(self._seqs)

    def length(self, request_id: str) -> int:
        """Positions every layer holds. Layers only differ after a forward pass failed
        partway, which the stage rolls back; the shortest is what all of them can use."""
        seq = self._seqs.get(request_id)
        return min(seq.lengths) if seq else 0

    def start(self, request_id: str) -> None:
        """Begin (or restart) a request with an empty cache."""
        self._seqs[request_id] = _Sequence(
            keys=[None] * self.num_layers, values=[None] * self.num_layers,
            lengths=[0] * self.num_layers,
        )

    def append(self, request_id: str, layer: int, k, v):
        """Add k, v ([1, kv_heads, n, head_dim]) and return the whole cached k, v."""
        import torch

        seq = self._seqs[request_id]
        n = k.shape[2]
        old = seq.lengths[layer]
        new = old + n
        buf_k = seq.keys[layer]
        if buf_k is None or buf_k.shape[2] < new:
            cap = max(self.initial_capacity, buf_k.shape[2] if buf_k is not None else 0)
            while cap < new:
                cap *= 2
            shape = (1, self.kv_heads, cap, self.head_dim)
            grown_k = torch.empty(shape, device=self.device, dtype=self.dtype)
            grown_v = torch.empty(shape, device=self.device, dtype=self.dtype)
            if old:
                grown_k[:, :, :old] = seq.keys[layer][:, :, :old]
                grown_v[:, :, :old] = seq.values[layer][:, :, :old]
            seq.keys[layer], seq.values[layer] = grown_k, grown_v
        seq.keys[layer][:, :, old:new] = k
        seq.values[layer][:, :, old:new] = v
        seq.lengths[layer] = new
        return seq.keys[layer][:, :, :new], seq.values[layer][:, :, :new]

    def truncate(self, request_id: str, length: int) -> None:
        """Keep only positions [0, length) (after a recovery the rest is recomputed)."""
        seq = self._seqs[request_id]
        if length > min(seq.lengths):
            raise ValueError(f"{request_id}: holds {min(seq.lengths)} positions, "
                             f"asked to keep {length}")
        seq.lengths = [length] * self.num_layers

    def export(self, request_id: str, start: int, end: int):
        """Copies of positions [start, end) of every layer: keys, values of shape
        [layers, kv_heads, end - start, head_dim], on the cache's device."""
        import torch

        seq = self._seqs[request_id]
        if end > min(seq.lengths):
            raise ValueError(f"{request_id}: holds {min(seq.lengths)} positions, not {end}")
        keys = torch.stack([k[0, :, start:end] for k in seq.keys])
        values = torch.stack([v[0, :, start:end] for v in seq.values])
        return keys, values

    def load(self, request_id: str, keys, values) -> None:
        """Start a request from saved KV: keys, values [layers, kv_heads, n, head_dim]."""
        if keys.shape[0] != self.num_layers:
            raise ValueError(f"checkpoint has {keys.shape[0]} layers, cache {self.num_layers}")
        self.start(request_id)
        if keys.shape[2] == 0:
            return
        for li in range(self.num_layers):
            self.append(request_id, li, keys[li][None].to(self.device, self.dtype),
                        values[li][None].to(self.device, self.dtype))

    def release(self, request_id: str) -> bool:
        return self._seqs.pop(request_id, None) is not None

    def request_ids(self) -> list[str]:
        return list(self._seqs)

    def clear(self) -> None:
        self._seqs.clear()

    def bytes_used(self) -> int:
        total = 0
        for seq in self._seqs.values():
            for k in seq.keys:
                if k is not None:
                    total += 2 * k.numel() * k.element_size()
        return total
