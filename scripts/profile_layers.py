"""Per-layer cost of a pipeline stage on this machine's first GPU (E6's cost model).

    python scripts/profile_layers.py --config configs/qwen1.5b.toml --out profile.json

Runs the stage code itself (StageModel.forward, with the input coming from host memory
as it does from the network) on a micro-batch shaped like the workload, and times it
with the GPU synchronised: decode steps (one token per request) and prefills (the whole
prompt). Middle stages of 1..14 layers give a straight-line fit, time = fixed + per_layer
x layers; the first stage's embedding and the last stage's norm + output head are
measured as extras on top of a middle stage of the same size (7 layers).

A stage's time is what its node does, CPU included: attention runs one request at a
time, so a micro-batch launches many small kernels and the CPU can matter as much as
the GPU. That is why placement is profiled per machine, not taken from GPU spec sheets.
"""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relaylm import config as cfg  # noqa: E402
from relaylm.determinism import enable_determinism  # noqa: E402


def fit(points: dict[int, float]) -> tuple[float, float]:
    """Least-squares line through (layers, ms): (fixed_ms, per_layer_ms)."""
    xs, ys = list(points), list(points.values())
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - slope * mx, slope


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/qwen1.5b.toml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=12, help="requests per micro-batch")
    parser.add_argument("--prompt", type=int, default=21, help="prompt tokens per request")
    parser.add_argument("--context", type=int, default=53,
                        help="tokens in each request's cache when decode timing starts")
    parser.add_argument("--steps", type=int, default=30, help="timed decode steps")
    parser.add_argument("--prefills", type=int, default=5, help="timed prefills")
    parser.add_argument("--layers", default="1,2,4,7,10,14",
                        help="middle-stage sizes to time (capped at the model's layers - 2)")
    args = parser.parse_args()

    enable_determinism(0)
    import torch

    from relaylm.model.qwen2 import Slot, StageModel
    from relaylm.model.spec import ModelSpec, resolve_model_dir
    from relaylm.model.weights import load_tensors, stage_tensor_names

    config = cfg.load(args.config)
    model_dir = resolve_model_dir(config.model.name, config.model.revision)
    spec = ModelSpec.from_dir(model_dir)
    n = spec.num_layers
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    weights = load_tensors(model_dir, stage_tensor_names(0, n, n, spec.tie_word_embeddings),
                           torch.float32, device)
    counts = sorted({min(int(x), n - 2) for x in args.layers.split(",")})
    span = min(7, n - 2)            # first and last stages are timed at this size
    gen = torch.Generator().manual_seed(0)

    def inputs(stage: StageModel, tokens: int):
        if stage.is_first:
            return {"token_ids": torch.randint(0, spec.vocab_size, (tokens,), generator=gen)}
        return {"hidden": torch.randn(tokens, spec.hidden_size, generator=gen) * 0.1}

    def timed(stage: StageModel, slots: list[Slot]) -> float:
        x = inputs(stage, sum(s.num_tokens for s in slots))
        sync()
        start = time.perf_counter()
        stage.forward(slots, **x)
        sync()
        return (time.perf_counter() - start) * 1000

    def measure(start: int, end: int) -> dict:
        stage = StageModel(spec, start, end, weights, device)
        ids = [f"r{i}" for i in range(args.batch)]
        # Prefill: the whole prompt of every request at once (released after each).
        prefill = []
        for rep in range(args.prefills + 1):
            ms = timed(stage, [Slot(r, 0, args.prompt, 0) for r in ids])
            stage.release(ids)
            if rep:                                 # the first one warms up
                prefill.append(ms)
        # Decode: fill each cache to --context, then time one-token steps.
        timed(stage, [Slot(r, 0, args.context, 0) for r in ids])
        decode = []
        for step in range(args.steps + 3):
            kv = args.context + step
            ms = timed(stage, [Slot(r, step + 1, 1, kv) for r in ids])
            if step >= 3:
                decode.append(ms)
        stage.release(ids)
        del stage
        return {"decode_ms": round(statistics.median(decode), 4),
                "prefill_ms": round(statistics.median(prefill), 4)}

    middle = {k: measure(1, 1 + k) for k in counts}
    first = measure(0, span)
    last = measure(n - span, n)
    result = {"host": socket.gethostname().split(".")[0],
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "model": config.model.name,
              "num_layers": n, "batch": args.batch, "prompt": args.prompt,
              "context": args.context, "middle": middle, "span": span, "first": first,
              "last": last}
    for kind in ("decode", "prefill"):
        fixed, per_layer = fit({k: v[f"{kind}_ms"] for k, v in middle.items()})
        mid = fixed + span * per_layer
        result[kind] = {"fixed_ms": round(fixed, 4), "per_layer_ms": round(per_layer, 4),
                        "first_extra_ms": round(first[f"{kind}_ms"] - mid, 4),
                        "last_extra_ms": round(last[f"{kind}_ms"] - mid, 4)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("host", "gpu", "decode", "prefill")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
