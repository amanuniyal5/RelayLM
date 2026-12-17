"""Live demo: a stage is killed while the client's stream keeps going.

    python scripts/demo.py --config configs/qwen1.5b.toml
    python scripts/demo.py --kill stage1 --at 20 --kill coordinator --at 60 --strategy C

Starts the coordinator, three stages and the standby (with the write-ahead log and the
restart supervisor), streams one long generation to the terminal, and kill -9s the named
processes when the stream reaches the given tokens. The text keeps flowing; a marker
shows where each fault hit and how long the client waited. At the end the output is
checked against the same prompt generated without faults, and each recovery is
summarised (what replaced what, KV kept, tokens replayed).

On Ada, inside an interactive allocation:
    srun --partition=u22 --account=research --gres=gpu:4 --cpus-per-task=8 --mem=48G \\
         --time=01:00:00 --pty bash
    source scripts/ada_env.sh && python scripts/demo.py
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relaylm.client import generate, stub_for  # noqa: E402
from relaylm.launch import Cluster, query_status  # noqa: E402

BOLD, DIM, RED, GREEN, RESET = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[0m"
PROMPT = ("Write a short history of the printing press, from Gutenberg's workshop to the "
          "spread of newspapers in the nineteenth century.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/qwen1.5b.toml")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--prompt-ids", default="",
                        help="comma-separated token ids instead of text (a model without a "
                             "tokenizer, for dry runs)")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--strategy", choices="ABC", default=None)
    parser.add_argument("--kill", action="append", default=None,
                        help="process to kill -9 (repeatable): stage0..2, standby, coordinator")
    parser.add_argument("--at", action="append", type=int, default=None,
                        help="token at which to kill the matching --kill")
    parser.add_argument("--no-check", action="store_true",
                        help="skip the fault-free reference run at the end")
    args = parser.parse_args()
    kills = list(zip(args.kill or ["stage1"], args.at or [30]))

    log_dir = Path(f"logs/demo/{time.strftime('%Y%m%d-%H%M%S')}")
    wal = os.environ.get("RELAYLM_WAL_DIR") or str(log_dir)
    print(f"{DIM}starting coordinator, 3 stages and the standby (logs in {log_dir}/){RESET}")
    with Cluster(args.config, log_dir=log_dir, quiet=True, restart=True,
                 strategy=args.strategy, wal=f"{wal}/demo.wal") as cluster:
        ready, crashed = cluster.wait_ready(900)
        if not ready:
            print(f"cluster not ready (crashed: {crashed}); see {log_dir}")
            return 1
        status = query_status(cluster.address)
        print(f"{DIM}ready: pipeline {' -> '.join(status.pipeline)}, strategy {status.strategy}"
              f"{', standby ' + status.standby if status.standby else ''}{RESET}\n")
        ids = [int(x) for x in args.prompt_ids.split(",") if x]
        prompt = {"prompt_token_ids": ids} if ids else {"prompt": args.prompt}
        print(f"{BOLD}{args.prompt_ids or args.prompt}{RESET}", end="", flush=True)

        stub = stub_for(cluster.address)
        pending = sorted(kills, key=lambda k: k[1])
        last = [time.perf_counter()]
        marks = []
        seen = {}          # epoch -> recovery record (a restarted coordinator forgets old ones)

        def collect():
            try:
                for r in query_status(cluster.address, timeout_s=30).recoveries:
                    seen[(r.epoch, r.reason)] = r
            except Exception:
                pass

        def on_token(event):
            now = time.perf_counter()
            gap = now - last[0]
            last[0] = now
            if marks and marks[-1][2] is None:
                marks[-1][2] = gap
                print(f"{GREEN}[resumed after {gap:.1f}s]{RESET}", end="")
                threading.Timer(0.5, collect).start()
            print(event.text or f"{DIM} {event.token_id}{RESET}", end="", flush=True)
            while pending and event.step >= pending[0][1]:
                victim, at = pending.pop(0)
                collect()
                cluster.signal(victim, signal.SIGKILL)
                marks.append([victim, at, None])
                print(f"{RED}[kill -9 {victim}]{RESET}", end="", flush=True)

        g = generate(stub, **prompt, max_new_tokens=args.max_new_tokens, timeout=900,
                     on_token=on_token, resume=True)
        print(f"\n\n{DIM}{len(g.token_ids)} tokens, finish {g.finish_reason}, "
              f"stream reconnected {g.resumes} times{RESET}")

        time.sleep(1.0)
        collect()
        status = query_status(cluster.address, timeout_s=30)
        for r in sorted(seen.values(), key=lambda r: r.epoch):
            if r.planned:
                print(f"{DIM}- reconfigured (epoch {r.epoch}): {r.reason}{RESET}")
                continue
            print(f"- recovery to epoch {r.epoch} ({r.reason}): "
                  f"{', '.join(r.replaced) or 'same workers'}; detect {r.detect_s:.2f}s, "
                  f"reconfigure {r.reconfigure_s:.2f}s, kept {r.kept_tokens} KV positions, "
                  f"replayed {r.replayed_tokens} tokens"
                  + (f" in {r.catch_up_s:.2f}s" if r.caught_up else ""))
        print(f"pipeline now {' -> '.join(status.pipeline)}"
              f"{', standby ' + status.standby if status.standby else ''}")

        if not args.no_check:
            ref = generate(stub, **prompt, max_new_tokens=args.max_new_tokens, timeout=900)
            same = ref.token_ids == g.token_ids
            print(f"\nsame prompt again without faults: "
                  f"{GREEN + 'identical output' if same else RED + 'DIFFERENT output'}{RESET}")
            return 0 if same else 1
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
