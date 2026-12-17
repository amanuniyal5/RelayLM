"""Our own Qwen2 layer loop for one pipeline stage.

Every operation mirrors Hugging Face transformers 4.46 `modeling_qwen2.py` with eager
attention, in the same order and on the same tensor shapes, so that at batch size 1 the
results match it bit for bit. Batches hold several requests: the linear layers run on all
of their tokens at once, while attention runs per request so each request sees exactly
the shapes it would see alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from relaylm.model.kv_cache import KVCache
from relaylm.model.spec import ModelSpec
from relaylm.model.weights import load_tensors, stage_tensor_names


@dataclass(frozen=True)
class Slot:
    """One request's part of a micro-batch (mirrors the RequestSlot message)."""
    request_id: str
    step: int        # tokens generated before this iteration; 0 = prefill
    num_tokens: int  # tokens this request adds now
    kv_length: int   # tokens already in its KV cache


# ---------------------------------------------------------------- HF-mirroring building blocks

def rms_norm(x, weight, eps: float):
    input_dtype = x.dtype
    h = x.to(torch.float32)
    variance = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(variance + eps)
    return weight * h.to(input_dtype)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(x, n_rep: int):
    batch, kv_heads, slen, head_dim = x.shape
    if n_rep == 1:
        return x.contiguous()
    x = x[:, :, None, :, :].expand(batch, kv_heads, n_rep, slen, head_dim)
    return x.reshape(batch, kv_heads * n_rep, slen, head_dim)


class Rotary:
    def __init__(self, head_dim: int, theta: float, device):
        # Computed on the CPU, as HF does at model construction, then moved.
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float()
                                    / head_dim))
        self.inv_freq = inv_freq.to(device)

    def __call__(self, positions, dtype):
        """positions: [1, n] int64 -> cos, sin: [1, n, head_dim]"""
        inv = self.inv_freq[None, :, None].float().expand(positions.shape[0], -1, 1)
        pos = positions[:, None, :].float()
        freqs = (inv.float() @ pos.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def causal_mask(n: int, kv_length: int, dtype, device):
    """[1, 1, n, kv_length + n]: finfo.min where a query may not look, -0.0 elsewhere,
    built the same way as HF's _prepare_4d_causal_attention_mask_with_cache_position."""
    total = kv_length + n
    cache_position = torch.arange(kv_length, total, device=device)
    mask = torch.full((n, total), fill_value=torch.finfo(dtype).min, dtype=dtype, device=device)
    mask *= torch.arange(total, device=device) > cache_position.reshape(-1, 1)
    return mask[None, None, :, :]


# ---------------------------------------------------------------- the stage

@dataclass
class Layer:
    in_norm: torch.Tensor
    q_w: torch.Tensor
    q_b: torch.Tensor
    k_w: torch.Tensor
    k_b: torch.Tensor
    v_w: torch.Tensor
    v_b: torch.Tensor
    o_w: torch.Tensor
    post_norm: torch.Tensor
    gate_w: torch.Tensor
    up_w: torch.Tensor
    down_w: torch.Tensor


class StageModel:
    def __init__(self, spec: ModelSpec, layer_start: int, layer_end: int, tensors: dict,
                 device, dtype=torch.float32):
        if not 0 <= layer_start < layer_end <= spec.num_layers:
            raise ValueError(f"bad layer range [{layer_start}, {layer_end})")
        self.spec = spec
        self.layer_start, self.layer_end = layer_start, layer_end
        self.is_first = layer_start == 0
        self.is_last = layer_end == spec.num_layers
        self.device, self.dtype = torch.device(device), dtype
        self.n_rep = spec.num_heads // spec.num_kv_heads

        self.embed = tensors["model.embed_tokens.weight"] if self.is_first else None
        self.layers = []
        for i in range(layer_start, layer_end):
            p = f"model.layers.{i}."
            a = p + "self_attn."
            self.layers.append(Layer(
                tensors[p + "input_layernorm.weight"],
                tensors[a + "q_proj.weight"], tensors[a + "q_proj.bias"],
                tensors[a + "k_proj.weight"], tensors[a + "k_proj.bias"],
                tensors[a + "v_proj.weight"], tensors[a + "v_proj.bias"],
                tensors[a + "o_proj.weight"],
                tensors[p + "post_attention_layernorm.weight"],
                tensors[p + "mlp.gate_proj.weight"], tensors[p + "mlp.up_proj.weight"],
                tensors[p + "mlp.down_proj.weight"],
            ))
        if self.is_last:
            self.final_norm = tensors["model.norm.weight"]
            self.lm_head = tensors["model.embed_tokens.weight" if spec.tie_word_embeddings
                                   else "lm_head.weight"]
        self.rotary = Rotary(spec.head_dim, spec.rope_theta, self.device)
        self.cache = KVCache(len(self.layers), spec.num_kv_heads, spec.head_dim,
                             self.device, dtype)

    @classmethod
    def load(cls, model_dir: str | Path, layer_start: int, layer_end: int, device,
             dtype=torch.float32) -> "StageModel":
        spec = ModelSpec.from_dir(model_dir)
        names = stage_tensor_names(layer_start, layer_end, spec.num_layers,
                                   spec.tie_word_embeddings)
        return cls(spec, layer_start, layer_end,
                   load_tensors(model_dir, names, dtype, device), device, dtype)

    # -------------------------------------------------------------- forward

    @torch.inference_mode()
    def forward(self, slots: list[Slot], token_ids=None, hidden=None, return_logits=False):
        """Run one micro-batch through this stage's layers.

        First stage takes token_ids [total_tokens]; later stages take hidden
        [total_tokens, hidden_size]. Returns hidden [total_tokens, hidden_size], or on the
        last stage the greedy next token per slot [num_slots] (int64), or with
        return_logits the last-token logits [num_slots, vocab] (fp32).
        """
        total = sum(s.num_tokens for s in slots)
        if self.is_first:
            if token_ids is None or token_ids.shape != (total,):
                raise ValueError(f"first stage needs token_ids of shape [{total}]")
            h = F.embedding(token_ids.to(self.device), self.embed)
        else:
            if hidden is None or hidden.shape != (total, self.spec.hidden_size):
                raise ValueError(f"stage needs hidden of shape [{total}, {self.spec.hidden_size}]")
            h = hidden.to(self.device, self.dtype)

        for s in slots:
            have = self.cache.length(s.request_id)
            if s.kv_length == 0:
                self.cache.start(s.request_id)
            elif have != s.kv_length:
                raise ValueError(f"{s.request_id}: cache holds {have} tokens, "
                                 f"batch says {s.kv_length}")

        rope = []
        for s in slots:
            positions = torch.arange(s.kv_length, s.kv_length + s.num_tokens,
                                     device=self.device)[None, :]
            cos, sin = self.rotary(positions, self.dtype)
            rope.append((cos.unsqueeze(1), sin.unsqueeze(1)))
        masks = [causal_mask(s.num_tokens, s.kv_length, self.dtype, self.device)
                 if s.num_tokens > 1 else None for s in slots]

        for li, layer in enumerate(self.layers):
            h = self._layer(li, layer, h, slots, rope, masks)

        if not self.is_last:
            return h
        h = rms_norm(h, self.final_norm, self.spec.rms_norm_eps)
        ends = torch.tensor([0] + [s.num_tokens for s in slots], device=self.device).cumsum(0)
        last = h[ends[1:] - 1]                    # last token of each request
        logits = F.linear(last, self.lm_head).float()
        return logits if return_logits else logits.argmax(dim=-1)

    def _layer(self, li, layer: Layer, h, slots, rope, masks):
        spec = self.spec
        residual = h
        x = rms_norm(h, layer.in_norm, spec.rms_norm_eps)
        q = F.linear(x, layer.q_w, layer.q_b)
        k = F.linear(x, layer.k_w, layer.k_b)
        v = F.linear(x, layer.v_w, layer.v_b)

        outs = []
        offset = 0
        for s, (cos, sin), mask in zip(slots, rope, masks):
            n = s.num_tokens
            qs = q[offset:offset + n].view(1, n, spec.num_heads, spec.head_dim).transpose(1, 2)
            ks = k[offset:offset + n].view(1, n, spec.num_kv_heads, spec.head_dim).transpose(1, 2)
            vs = v[offset:offset + n].view(1, n, spec.num_kv_heads, spec.head_dim).transpose(1, 2)
            offset += n
            qs = (qs * cos) + (rotate_half(qs) * sin)
            ks = (ks * cos) + (rotate_half(ks) * sin)
            k_all, v_all = self.cache.append(s.request_id, li, ks, vs)
            k_all = repeat_kv(k_all, self.n_rep)
            v_all = repeat_kv(v_all, self.n_rep)
            w = torch.matmul(qs, k_all.transpose(2, 3)) / math.sqrt(spec.head_dim)
            if mask is not None:
                w = w + mask
            w = F.softmax(w, dim=-1, dtype=torch.float32).to(qs.dtype)
            o = torch.matmul(w, v_all)
            o = o.transpose(1, 2).contiguous().reshape(1, n, spec.hidden_size)
            outs.append(o[0])
        attn = outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

        h = residual + F.linear(attn, layer.o_w)
        residual = h
        x = rms_norm(h, layer.post_norm, spec.rms_norm_eps)
        x = F.linear(F.silu(F.linear(x, layer.gate_w)) * F.linear(x, layer.up_w), layer.down_w)
        return residual + x

    def release(self, request_ids) -> None:
        for rid in request_ids:
            self.cache.release(rid)
