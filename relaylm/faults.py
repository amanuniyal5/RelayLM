"""Fault injection: kill -9 a worker, or pause it (SIGSTOP) and resume it (SIGCONT).

    python -m relaylm.faults --log-dir logs/<run> kill stage1
    python -m relaylm.faults --log-dir logs/<run> pause stage1 --seconds 4

The launcher keeps process ids in <log-dir>/pids.json. Experiments pick victims and
injection points from a seeded FaultPlan, so a run can be repeated exactly.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import time
from pathlib import Path


def kill(pid: int) -> None:
    os.kill(pid, signal.SIGKILL)


def pause(pid: int) -> None:
    os.kill(pid, signal.SIGSTOP)


def resume(pid: int) -> None:
    os.kill(pid, signal.SIGCONT)


def pids(log_dir: str | Path) -> dict[str, int]:
    return json.loads((Path(log_dir) / "pids.json").read_text())


class FaultPlan:
    """Seeded choices for fault experiments: which worker, and after how many tokens."""

    def __init__(self, seed: int):
        self.seed = seed
        self._rng = random.Random(seed)

    def victim(self, candidates: list[str]) -> str:
        return self._rng.choice(sorted(candidates))

    def after_tokens(self, low: int, high: int) -> int:
        """An injection point in [low, high]."""
        return self._rng.randint(low, high)

    def sample(self, items: list, k: int) -> list:
        return self._rng.sample(items, k)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-dir", required=True, help="launcher log directory")
    parser.add_argument("action", choices=["kill", "pause", "resume"])
    parser.add_argument("worker")
    parser.add_argument("--seconds", type=float, default=0,
                        help="with pause: resume after this long (0 = stay paused)")
    args = parser.parse_args(argv)

    pid = pids(args.log_dir)[args.worker]
    if args.action == "kill":
        kill(pid)
        print(f"killed {args.worker} (pid {pid})")
    elif args.action == "resume":
        resume(pid)
        print(f"resumed {args.worker} (pid {pid})")
    else:
        pause(pid)
        print(f"paused {args.worker} (pid {pid})")
        if args.seconds:
            time.sleep(args.seconds)
            resume(pid)
            print(f"resumed {args.worker} after {args.seconds:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
