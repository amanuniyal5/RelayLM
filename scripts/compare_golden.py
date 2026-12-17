"""Compare two output files token by token.

    python scripts/compare_golden.py golden/Qwen--Qwen2.5-0.5B/gtx-1080-ti.jsonl \
        golden/Qwen--Qwen2.5-0.5B/rtx-2080-ti.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relaylm.correctness import compare, load_outputs, summarize  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("golden")
    parser.add_argument("candidate")
    args = parser.parse_args()

    diffs = compare(load_outputs(args.golden), load_outputs(args.candidate))
    for d in diffs:
        status = "exact" if d.exact else f"diverges at token {d.first_divergence}"
        print(f"  {d.id}: {status} ({d.matched}/{d.golden_len} matched)")
    summary = summarize(diffs)
    print(json.dumps(summary))
    return 0 if summary["exact_matches"] == summary["prompts"] else 1


if __name__ == "__main__":
    sys.exit(main())
