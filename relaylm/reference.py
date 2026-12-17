"""Single-process greedy reference, the ground truth every pipeline run is compared with."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ReferenceOutput:
    id: str
    prompt: str
    prompt_token_ids: list[int]
    output_token_ids: list[int]
    finish_reason: str  # "eos" or "length"
    output_text: str = ""

    def to_json(self) -> dict:
        return asdict(self)


def device_tag(device) -> str:
    """Short, filename-safe name for the hardware a golden file was made on."""
    import torch

    from relaylm.gpu import device_tag_from_name

    device = torch.device(device)
    if device.type != "cuda":
        return device.type
    return device_tag_from_name(torch.cuda.get_device_name(device))


def load_model(name: str, revision: str, device):
    """fp32 with eager attention: the plain implementation our own layer loop will mirror."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=torch.float32, attn_implementation="eager",
    )
    return tokenizer, model.to(device).eval()


def greedy_generate(model, prompt_ids: list[int], max_new_tokens: int,
                    eos_ids: set[int]) -> tuple[list[int], str]:
    """Batch size 1, greedy, stops at EOS or max_new_tokens."""
    import torch

    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        out = model.generate(
            ids, attention_mask=torch.ones_like(ids), do_sample=False, num_beams=1,
            max_new_tokens=max_new_tokens, eos_token_id=sorted(eos_ids),
            pad_token_id=min(eos_ids),
        )
    new = out[0, len(prompt_ids):].tolist()
    finish = "eos" if new and new[-1] in eos_ids else "length"
    return new, finish


def eos_token_ids(model, tokenizer) -> set[int]:
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, list) else [ids]) if ids is not None else set()
    if tokenizer is not None and tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids
