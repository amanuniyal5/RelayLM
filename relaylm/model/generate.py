"""Greedy generation through a chain of StageModels in one process (no networking).

Used to check our layer loop against Hugging Face before blaming the pipeline.
"""

from __future__ import annotations

import torch

from relaylm.model.qwen2 import Slot, StageModel


def run_chain(stages: list[StageModel], slots: list[Slot], token_ids):
    x = stages[0].forward(slots, token_ids=token_ids)
    for stage in stages[1:]:
        x = stage.forward(slots, hidden=x)
    return x


def greedy_generate(stages: list[StageModel], prompt_ids: list[int], max_new_tokens: int,
                    eos_ids: set[int], request_id: str = "r") -> tuple[list[int], str]:
    out: list[int] = []
    finish = "length"
    try:
        tokens = torch.tensor(prompt_ids, dtype=torch.long)
        kv = 0
        while len(out) < max_new_tokens:
            slot = Slot(request_id, len(out), len(tokens), kv)
            nxt = int(run_chain(stages, [slot], tokens)[0])
            kv += len(tokens)
            out.append(nxt)
            if nxt in eos_ids:
                finish = "eos"
                break
            tokens = torch.tensor([nxt], dtype=torch.long)
    finally:
        for s in stages:
            s.release([request_id])
    return out, finish
