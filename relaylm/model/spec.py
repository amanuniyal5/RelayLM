"""Where a model's files are and what shape it has."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_positions: int
    tie_word_embeddings: bool
    eos_token_ids: tuple[int, ...]

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "ModelSpec":
        model_dir = Path(model_dir)
        c = json.loads((model_dir / "config.json").read_text())
        if c.get("model_type") != "qwen2":
            raise ValueError(f"only qwen2 models are supported, got {c.get('model_type')!r}")
        eos = c.get("eos_token_id")
        gen_path = model_dir / "generation_config.json"
        if gen_path.exists():
            eos = json.loads(gen_path.read_text()).get("eos_token_id", eos)
        eos = eos if isinstance(eos, list) else [eos] if eos is not None else []
        return cls(
            num_layers=c["num_hidden_layers"],
            hidden_size=c["hidden_size"],
            num_heads=c["num_attention_heads"],
            num_kv_heads=c["num_key_value_heads"],
            intermediate_size=c["intermediate_size"],
            vocab_size=c["vocab_size"],
            rms_norm_eps=c["rms_norm_eps"],
            rope_theta=float(c.get("rope_theta", 10000.0)),
            max_positions=c["max_position_embeddings"],
            tie_word_embeddings=c.get("tie_word_embeddings", False),
            eos_token_ids=tuple(sorted(set(eos))),
        )


def resolve_model_dir(name: str, revision: str = "main", weights: bool = True) -> Path:
    """Local directory holding the model's files.

    `name` is either a local directory or a Hugging Face repo id. Repo files come from the
    local cache when present, otherwise they are downloaded. weights=False fetches only the
    config and tokenizer (the coordinator doesn't need the weights).
    """
    path = Path(name)
    if path.is_dir():
        return path

    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.txt"] + (["*.safetensors"] if weights else [])
    try:
        return Path(snapshot_download(name, revision=revision, allow_patterns=patterns,
                                      local_files_only=True))
    except Exception:  # not cached yet (huggingface_hub raises several error types here)
        return Path(snapshot_download(name, revision=revision, allow_patterns=patterns))
