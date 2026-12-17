"""Phase 1 gate: the pipeline matches the golden outputs, and micro-batching raises throughput.

    python scripts/phase1_gate.py --config configs/local.toml

Steps:
  1. Our layer loop in one process (all layers, first GPU) vs the golden file.
  2. Pipeline with one micro-batch per stage: golden prompts one at a time (must match
     exactly), then all at once (batched; match rate reported), then a load test.
  3. Pipeline with a single micro-batch group: the same load test.
Pass = step 2 one-at-a-time matches 20/20 and throughput in 2 beats 3.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relaylm import config as cfg  # noqa: E402
from relaylm.bench import load_prompt_ids, run_load  # noqa: E402
from relaylm.client import generate, stub_for  # noqa: E402
from relaylm.correctness import compare, summarize  # noqa: E402
from relaylm.gpu import device_tag_from_name, first_gpu_name  # noqa: E402
from relaylm.launch import Cluster  # noqa: E402


def golden_path(config: cfg.ClusterConfig, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    name = first_gpu_name()
    tag = device_tag_from_name(name) if name else "cpu"
    path = Path("golden") / config.model.name.replace("/", "--") / f"{tag}.jsonl"
    if not path.exists():
        raise SystemExit(f"no golden file {path}; pass --golden")
    return path


def load_golden(path: Path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    meta_path = path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    max_new = meta.get("max_new_tokens") or max(len(r["output_token_ids"]) for r in rows)
    return rows, {r["id"]: r["output_token_ids"] for r in rows}, max_new


def own_single_process(config, rows, max_new):
    import torch

    from relaylm.determinism import enable_determinism
    from relaylm.model.generate import greedy_generate
    from relaylm.model.qwen2 import StageModel
    from relaylm.model.spec import ModelSpec, resolve_model_dir

    enable_determinism(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = resolve_model_dir(config.model.name, config.model.revision)
    spec = ModelSpec.from_dir(model_dir)
    model = StageModel.load(model_dir, 0, spec.num_layers, device)
    eos = set(spec.eos_token_ids)
    out = {r["id"]: greedy_generate([model], r["prompt_token_ids"], max_new, eos)[0]
           for r in rows}
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def pipeline_outputs(address, rows, max_new, concurrent: bool):
    stub = stub_for(address)
    call = lambda r: generate(stub, prompt_token_ids=r["prompt_token_ids"],  # noqa: E731
                              max_new_tokens=max_new, timeout=600)
    if concurrent:
        with ThreadPoolExecutor(len(rows)) as pool:
            gens = list(pool.map(call, rows))
    else:
        gens = [call(r) for r in rows]
    bad = [g for g in gens if g.finish_reason not in ("eos", "length")]
    if bad:
        raise RuntimeError(f"{len(bad)} requests failed, e.g. {bad[0].finish_reason}: {bad[0].error}")
    return {r["id"]: g.token_ids for r, g in zip(rows, gens)}


def report(name, golden, outputs):
    diffs = compare(golden, outputs)
    s = summarize(diffs)
    first = sorted(d.first_divergence for d in diffs if not d.exact)
    s["first_divergences"] = first
    print(f"  {name:<34} {s['exact_matches']}/{s['prompts']} exact, "
          f"token match {s['token_match_rate']:.3f}"
          + (f", diverges at {first}" if first else ""))
    return s


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/local.toml")
    parser.add_argument("--golden", default=None, help="golden .jsonl (default: by GPU type)")
    parser.add_argument("--requests", type=int, default=48, help="load-test requests")
    parser.add_argument("--out", default="results/phase1")
    parser.add_argument("--skip-own", action="store_true")
    args = parser.parse_args()

    config = cfg.load(args.config)
    gpath = golden_path(config, args.golden)
    rows, golden, max_new = load_golden(gpath)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    result = {"host": socket.gethostname(), "gpu": first_gpu_name() or "cpu",
              "golden": str(gpath), "max_new_tokens": max_new, "stages": len(config.stages),
              "created": stamp}
    print(f"golden {gpath} ({len(rows)} prompts, {max_new} new tokens)")

    print("\n1. our layer loop, one process")
    if not args.skip_own:
        t = time.perf_counter()
        result["own_single_process"] = report("all layers, batch size 1", golden,
                                              own_single_process(config, rows, max_new))
        result["own_single_process"]["seconds"] = round(time.perf_counter() - t, 1)

    load = load_prompt_ids(gpath, args.requests)
    for mb in (config.microbatches, 1):
        print(f"\n{2 if mb != 1 else 3}. pipeline, {mb} micro-batch group(s)")
        with Cluster(args.config, log_dir=f"logs/phase1/{stamp}-mb{mb}", microbatches=mb,
                     quiet=True) as cluster:
            ready, crashed = cluster.wait_ready(600)
            if not ready:
                raise SystemExit(f"cluster not ready (crashed: {crashed}); see {cluster.log_dir}")
            key = f"mb{mb}"
            result[key] = {}
            if mb == config.microbatches:
                result[key]["one_at_a_time"] = report(
                    "golden prompts one at a time", golden,
                    pipeline_outputs(cluster.address, rows, max_new, concurrent=False))
                result[key]["all_at_once"] = report(
                    f"golden prompts all {len(rows)} at once", golden,
                    pipeline_outputs(cluster.address, rows, max_new, concurrent=True))
            run_load(cluster.address, load[:4], max_new)  # warm-up
            bench, _ = run_load(cluster.address, load, max_new)
            result[key]["load"] = bench
            print(f"  load test, {args.requests} requests:   "
                  f"{bench['throughput_tok_s']} tok/s, TTFT p50 {bench['ttft_ms_p50']} ms, "
                  f"latency p50 {bench['latency_s_p50']} s, errors {bench['errors']}")

    s_key, one_key = f"mb{config.microbatches}", "mb1"
    exact = result[s_key]["one_at_a_time"]["exact_matches"] == len(rows)
    speedup = (result[s_key]["load"]["throughput_tok_s"]
               / result[one_key]["load"]["throughput_tok_s"])
    result["speedup"] = round(speedup, 2)
    result["pass"] = bool(exact and speedup > 1.0 and result[s_key]["load"]["errors"] == 0)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{result['host'].split('.')[0]}_{device_tag_from_name(result['gpu'])}"
    if "0.5B" not in config.model.name:     # the Phase 1 files of Qwen2.5-0.5B keep their names
        name += "_" + config.model.name.split("/")[-1].lower()
    path = out / f"{name}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nthroughput with {config.microbatches} micro-batches vs 1: {speedup:.2f}x")
    print(f"results: {path}")
    print("PHASE 1 GATE:", "PASS" if result["pass"] else "FAIL")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
