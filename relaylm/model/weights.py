"""Load only the tensors a stage needs from a model's safetensors files."""

from __future__ import annotations

import json
from pathlib import Path


def _tensor_files(model_dir: Path) -> dict[str, Path]:
    """Map every tensor name to the safetensors file that holds it."""
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        return {name: model_dir / file for name, file in weight_map.items()}
    from safetensors import safe_open

    single = model_dir / "model.safetensors"
    with safe_open(single, framework="pt") as f:
        return {name: single for name in f.keys()}


def stage_tensor_names(layer_start: int, layer_end: int, num_layers: int,
                       tie_word_embeddings: bool) -> list[str]:
    names = []
    if layer_start == 0:
        names.append("model.embed_tokens.weight")
    for i in range(layer_start, layer_end):
        p = f"model.layers.{i}."
        names += [p + "input_layernorm.weight", p + "post_attention_layernorm.weight"]
        for proj in ("q", "k", "v"):
            names += [f"{p}self_attn.{proj}_proj.weight", f"{p}self_attn.{proj}_proj.bias"]
        names.append(p + "self_attn.o_proj.weight")
        names += [f"{p}mlp.{m}_proj.weight" for m in ("gate", "up", "down")]
    if layer_end == num_layers:
        names.append("model.norm.weight")
        names.append("model.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight")
    return list(dict.fromkeys(names))


def load_tensors(model_dir: str | Path, names: list[str], dtype, device) -> dict:
    """Read the named tensors and convert them, e.g. bf16 checkpoint -> fp32 like
    from_pretrained(torch_dtype=torch.float32) does."""
    from safetensors import safe_open

    model_dir = Path(model_dir)
    files = _tensor_files(model_dir)
    missing = [n for n in names if n not in files]
    if missing:
        raise KeyError(f"checkpoint lacks {missing[:3]}")
    by_file: dict[Path, list[str]] = {}
    for n in names:
        by_file.setdefault(files[n], []).append(n)
    out = {}
    for path, file_names in by_file.items():
        with safe_open(path, framework="pt") as f:
            for n in file_names:
                out[n] = f.get_tensor(n).to(dtype).to(device)
    return out
