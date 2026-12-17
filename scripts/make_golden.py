"""Generate golden outputs: single-process greedy decoding of the fixed prompts.

    python scripts/make_golden.py --model Qwen/Qwen2.5-0.5B [--device cuda] [--max-new-tokens 64]

Writes golden/<model>/<device>.jsonl (one line per prompt) and a .meta.json beside it.
Runs every prompt twice and fails if the two runs differ, so a golden file is only
written when this machine is deterministic.
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relaylm.determinism import enable_determinism  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--prompts", default="prompts/golden_prompts.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--out-dir", default="golden")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    enable_determinism(0)
    import torch
    import transformers

    from relaylm.reference import (ReferenceOutput, device_tag, eos_token_ids,
                                   greedy_generate, load_model)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = device_tag(device)

    prompts = [json.loads(line) for line in open(args.prompts) if line.strip()]
    tokenizer, model = load_model(args.model, args.revision, device)
    eos = eos_token_ids(model, tokenizer)
    print(f"{args.model} on {device} ({tag}), {len(prompts)} prompts, "
          f"{args.max_new_tokens} new tokens, eos={sorted(eos)}")

    outputs = []
    start = time.monotonic()
    for p in prompts:
        ids = tokenizer(p["prompt"]).input_ids
        runs = [greedy_generate(model, ids, args.max_new_tokens, eos)
                for _ in range(args.repeats)]
        if any(r != runs[0] for r in runs[1:]):
            print(f"NOT DETERMINISTIC: prompt {p['id']} gave different outputs across runs")
            return 1
        new, finish = runs[0]
        outputs.append(ReferenceOutput(p["id"], p["prompt"], ids, new, finish,
                                       tokenizer.decode(new)))
        print(f"  {p['id']}: {len(ids):>4} prompt tokens -> {len(new):>3} new ({finish})")
    elapsed = time.monotonic() - start

    out_dir = Path(args.out_dir) / args.model.replace("/", "--")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}.jsonl"
    with open(path, "w") as f:
        for o in outputs:
            f.write(json.dumps(o.to_json(), ensure_ascii=False) + "\n")

    meta = {
        "model": args.model,
        "revision": args.revision,
        "commit": getattr(model.config, "_commit_hash", None),
        "dtype": "float32",
        "attn_implementation": "eager",
        "max_new_tokens": args.max_new_tokens,
        "device": device,
        "device_name": torch.cuda.get_device_name(device) if device.startswith("cuda")
        else platform.processor() or "cpu",
        "host": socket.gethostname(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "repeats_identical": args.repeats,
        "seconds": round(elapsed, 1),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / f"{tag}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {path} ({elapsed:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
