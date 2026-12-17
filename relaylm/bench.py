"""Load generator: send many requests and measure throughput and latency.

    python -m relaylm.bench --address localhost:50050 --requests 48 --max-new-tokens 64
    python -m relaylm.bench --requests 96 --rate 4      # open loop: Poisson arrivals, 4/s

Closed loop (default): every request is sent at once (or `--concurrency` at a time).
Open loop: requests arrive at exponentially distributed gaps (seeded), whether or not
earlier ones have finished, which is what a request-rate sweep needs.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from relaylm.client import Generation, generate, stub_for


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def summarize(results: list[Generation]) -> dict:
    done = [g for g in results if g.finish_reason in ("eos", "length")]
    tokens = sum(len(g.token_ids) for g in done)
    start = min(g.submitted_at for g in results)
    end = max(g.finished_at for g in results)
    ttft = [g.ttft_s * 1000 for g in done if g.ttft_s is not None]
    latency = [g.latency_s for g in done]
    per_token = [(g.latency_s - g.ttft_s) * 1000 / (len(g.token_ids) - 1)
                 for g in done if len(g.token_ids) > 1]
    return {
        "requests": len(results),
        "completed": len(done),
        "errors": len(results) - len(done),
        "tokens": tokens,
        "wall_s": round(end - start, 3),
        "throughput_tok_s": round(tokens / (end - start), 2),
        "ttft_ms_p50": round(percentile(ttft, 50), 1),
        "ttft_ms_p99": round(percentile(ttft, 99), 1),
        "latency_s_p50": round(percentile(latency, 50), 3),
        "latency_s_p99": round(percentile(latency, 99), 3),
        "ms_per_token_mean": round(statistics.fmean(per_token), 2) if per_token else None,
    }


def run_load(address: str, prompts: list[list[int]], max_new_tokens: int,
             concurrency: int | None = None, timeout: float = 600) -> tuple[dict, list[Generation]]:
    stub = stub_for(address)
    with ThreadPoolExecutor(concurrency or len(prompts)) as pool:
        results = list(pool.map(
            lambda p: generate(stub, prompt_token_ids=p, max_new_tokens=max_new_tokens,
                               timeout=timeout), prompts))
    return summarize(results), results


def run_open_loop(address: str, prompts: list[list[int]], max_new_tokens: int, rate: float,
                  seed: int = 0, timeout: float = 600) -> tuple[dict, list[Generation]]:
    """Send prompts at Poisson arrivals of `rate` per second."""
    stub = stub_for(address)
    rng = random.Random(seed)
    results: list[Generation | None] = [None] * len(prompts)

    def one(i, p):
        results[i] = generate(stub, prompt_token_ids=p, max_new_tokens=max_new_tokens,
                              timeout=timeout)

    threads = []
    next_at = time.perf_counter()
    for i, p in enumerate(prompts):
        delay = next_at - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        t = threading.Thread(target=one, args=(i, p), daemon=True)
        t.start()
        threads.append(t)
        next_at += rng.expovariate(rate)
    for t in threads:
        t.join()
    done = [g for g in results if g is not None]
    summary = summarize(done)
    summary["offered_rate"] = rate
    return summary, done


def load_prompt_ids(path: str | Path, n: int) -> list[list[int]]:
    """Prompt token ids from a golden file, repeated to n requests."""
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return [rows[i % len(rows)]["prompt_token_ids"] for i in range(n)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--address", default="localhost:50050")
    parser.add_argument("--prompts", default="golden/Qwen--Qwen2.5-0.5B/rtx-2080-ti.jsonl",
                        help="golden file to take prompt token ids from")
    parser.add_argument("--requests", type=int, default=48)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--rate", type=float, default=0,
                        help="open loop: requests per second (0 = all at once)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    prompts = load_prompt_ids(args.prompts, args.requests)
    if args.rate:
        summary, _ = run_open_loop(args.address, prompts, args.max_new_tokens, args.rate,
                                   args.seed)
    else:
        summary, _ = run_load(args.address, prompts, args.max_new_tokens, args.concurrency)
    print(json.dumps(summary, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
