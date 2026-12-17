"""Compare a run's outputs with a golden file, token by token."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Diff:
    id: str
    golden_len: int
    candidate_len: int
    matched: int                  # tokens equal before the first divergence
    first_divergence: int | None  # 0-based index of the first differing token; None = identical

    @property
    def exact(self) -> bool:
        return self.first_divergence is None


def compare_tokens(id: str, golden: list[int], candidate: list[int]) -> Diff:
    matched = 0
    for g, c in zip(golden, candidate):
        if g != c:
            break
        matched += 1
    identical = matched == len(golden) == len(candidate)
    return Diff(id, len(golden), len(candidate), matched, None if identical else matched)


def load_outputs(path: str | Path) -> dict[str, list[int]]:
    outputs = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                outputs[row["id"]] = row["output_token_ids"]
    return outputs


def compare(golden: dict[str, list[int]], candidate: dict[str, list[int]]) -> list[Diff]:
    missing = set(golden) - set(candidate)
    if missing:
        raise ValueError(f"candidate is missing {len(missing)} prompts: {sorted(missing)[:5]}")
    return [compare_tokens(k, golden[k], candidate[k]) for k in golden]


def summarize(diffs: list[Diff]) -> dict:
    total = sum(d.golden_len for d in diffs)
    matched = sum(d.matched for d in diffs)
    return {
        "prompts": len(diffs),
        "exact_matches": sum(d.exact for d in diffs),
        # Share of golden tokens reproduced before each prompt's first divergence.
        "token_match_rate": matched / total if total else 1.0,
    }
