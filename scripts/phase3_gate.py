"""Phase 3 gate (feature freeze): all three recovery strategies run on one node under the
fault scripts, the coordinator survives kill -9, and lost or delayed messages change
nothing.

    python scripts/phase3_gate.py --config configs/qwen1.5b.toml [--seed 1] [--trials 4]

For each strategy A, B and C, a fresh cluster (3 stages plus the standby; the launcher
restarts any worker that exits):
  1. kill -9 one request at a time: a seeded stage, after a seeded number of tokens of a
     golden prompt. The output must match golden exactly.
  2. kill -9 with all golden prompts at once: match rate, KV kept and tokens replayed.
In the strategy C cluster, which also has a write-ahead log:
  3. kill -9 the coordinator with all prompts in flight. The launcher restarts it, it
     carries on from the log, the clients resume their streams. Must match golden.
Then a cluster behind the delay/drop proxy (strategy A):
  4. all prompts at once while 2% of Forward and ReportTokens calls are silently dropped
     and every call is delayed 2 +- 1 ms. Must match golden, with no reconfiguration.

Pass = every trial in 1 exact for every strategy, 2 without client errors, B and C replay
fewer tokens than A in 1, 3 exact, 4 exact.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import time
import tomllib
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relaylm import config as cfg  # noqa: E402
from relaylm.client import generate, stub_for  # noqa: E402
from relaylm.faults import FaultPlan  # noqa: E402
from relaylm.gpu import device_tag_from_name, first_gpu_name  # noqa: E402
from relaylm.launch import Cluster, query_status, standby_ready  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase1_gate import golden_path, load_golden  # noqa: E402
from phase2_gate import (Stream, incarnation, match, recovery_dict, run_streams,  # noqa: E402
                         wait_for)

STRATEGIES = ("A", "B", "C")


class ResumingStream(Stream):
    """A stream that reconnects (resume_from_step) when the coordinator goes away."""

    def run(self):
        try:
            self.result = generate(self.stub, prompt_token_ids=self.row["prompt_token_ids"],
                                   max_new_tokens=self.max_new, timeout=900,
                                   on_token=self.on_token, resume=True)
            if self.result.finish_reason not in ("eos", "length"):
                self.error = f"{self.result.finish_reason}: {self.result.error}"
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
        return self


def status_of(cluster: Cluster, timeout_s: float = 120.0):
    """Status, waiting for a coordinator that is restarting."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return query_status(cluster.address, timeout_s=5)
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


class StrategyRun:
    def __init__(self, cluster: Cluster, rows, golden, max_new, plan: FaultPlan):
        self.cluster, self.rows, self.golden, self.max_new = cluster, rows, golden, max_new
        self.plan = plan
        self.stub = stub_for(cluster.address)
        self.strategy = cluster.config.recovery.strategy
        self.dead: set[tuple[str, int]] = set()

    def status(self):
        return status_of(self.cluster)

    def settled(self) -> bool:
        s = self.status()
        n = len(self.cluster.config.workers)
        ok = len(s.workers) == n and not s.recovering and all(
            w.state == "alive" and (w.worker_id, w.incarnation) not in self.dead
            for w in s.workers)
        return ok and standby_ready(s, self.cluster.config)

    def wait_settled(self, timeout_s=300) -> None:
        """Every worker back as a live incarnation, nothing being reconfigured (twice,
        half a second apart, so a recovery that is just starting is not missed)."""
        def quiet():
            if not self.settled():
                return False
            time.sleep(0.5)
            return self.settled()

        if not wait_for(quiet, timeout_s, 0.25):
            raise SystemExit(f"cluster did not settle within {timeout_s}s; "
                             f"see {self.cluster.log_dir}")

    def recovery_after(self, before: int):
        """The first unplanned recovery after `before` records, once caught up."""
        def find():
            return next((r for r in list(self.status().recoveries)[before:]
                         if not r.planned), None)
        if find() is None:
            return None
        wait_for(lambda: find().caught_up, 120)
        return find()

    def kill_one_at_a_time(self, trials: int) -> list[dict]:
        candidates = [r for r in self.rows if len(self.golden[r["id"]]) >= 12]
        out = []
        for i, row in enumerate(self.plan.sample(candidates, min(trials, len(candidates)))):
            self.wait_settled()
            status = self.status()
            victim = self.plan.victim(list(status.pipeline))
            self.dead.add((victim, incarnation(status, victim)))
            at = self.plan.after_tokens(8, len(self.golden[row["id"]]) - 2)
            before = len(status.recoveries)
            killed = []

            def trigger(event, victim=victim, at=at):
                if event.step == at and not killed:
                    killed.append(True)
                    self.cluster.signal(victim, signal.SIGKILL)

            s = Stream(self.stub, row, self.max_new, trigger).run()
            rec = self.recovery_after(before)
            exact = s.tokens == self.golden[row["id"]] and not s.error
            out.append({"prompt": row["id"], "victim": victim, "killed_after_tokens": at,
                        "exact": exact, "error": s.error, "client_max_gap_s": s.max_gap_s,
                        "recovery": recovery_dict(rec) if rec else None})
            print(f"  {self.strategy} trial {i + 1}: kill {victim:<8} after {at:>2} tokens of "
                  f"{row['id']:<4} {'exact' if exact else 'MISMATCH ' + s.error}; stall "
                  f"{s.max_gap_s:.2f}s"
                  + (f" (detect {rec.detect_s:.2f}, wait {rec.wait_s:.2f}, reconfigure "
                     f"{rec.reconfigure_s:.2f}, replay {rec.catch_up_s:.2f}s); kept "
                     f"{rec.kept_tokens} KV, replayed {rec.replayed_tokens} tokens -> "
                     f"{', '.join(rec.replaced) or 'same workers'}" if rec else ", NO RECOVERY"))
        return out

    def kill_batched(self) -> dict:
        self.wait_settled()
        status = self.status()
        victim = self.plan.victim(list(status.pipeline))
        self.dead.add((victim, incarnation(status, victim)))
        at_total = self.plan.after_tokens(len(self.rows) * 4, len(self.rows) * 12)
        before = len(status.recoveries)
        lock, count, killed = threading.Lock(), [0], []

        def trigger(event):
            with lock:
                count[0] += 1
                if count[0] >= at_total and not killed:
                    killed.append(True)
                    self.cluster.signal(victim, signal.SIGKILL)

        streams = run_streams([Stream(self.stub, r, self.max_new, trigger) for r in self.rows])
        rec = self.recovery_after(before)
        m = match(self.golden, streams)
        print(f"  {self.strategy} batched: kill {victim} after {at_total} tokens: "
              f"{m['exact_matches']}/{m['prompts']} exact, errors {len(m['errors'])}"
              + (f"; kept {rec.kept_tokens} KV, replayed {rec.replayed_tokens} tokens of "
                 f"{rec.replayed_requests} requests in {rec.catch_up_s:.2f}s, "
                 f"{rec.replay_mismatches} mismatches" if rec else "; NO RECOVERY"))
        return {"victim": victim, "killed_after_total_tokens": at_total, "match": m,
                "max_client_gap_s": max(s.max_gap_s for s in streams),
                "recovery": recovery_dict(rec) if rec else None}

    def kill_coordinator(self) -> dict:
        self.wait_settled()
        before_epoch = self.status().epoch
        at_total = self.plan.after_tokens(len(self.rows) * 4, len(self.rows) * 12)
        restarts = len(self.cluster.restarts)
        lock, count, killed = threading.Lock(), [0], []

        def trigger(event):
            with lock:
                count[0] += 1
                if count[0] >= at_total and not killed:
                    killed.append(time.monotonic())
                    self.cluster.signal("coordinator", signal.SIGKILL)

        streams = run_streams([ResumingStream(self.stub, r, self.max_new, trigger)
                               for r in self.rows])
        restarted = any(n == "coordinator" for n, _ in self.cluster.restarts[restarts:])
        status = self.status()
        rec = next((r for r in status.recoveries if "coordinator restarted" in r.reason), None)
        m = match(self.golden, streams)
        resumed = sum(1 for s in streams if s.result and s.result.resumes)
        attempts = sum(s.result.resumes for s in streams if s.result)
        print(f"  kill -9 coordinator after {at_total} tokens: "
              f"{'restarted' if restarted else 'NOT RESTARTED'}, {resumed} streams resumed "
              f"({attempts} reconnect attempts), "
              f"{m['exact_matches']}/{m['prompts']} exact, errors {len(m['errors'])}, "
              f"longest client gap {max(s.max_gap_s for s in streams):.2f}s"
              + (f"; epoch {before_epoch} -> {status.epoch}, kept {rec.kept_tokens} KV, "
                 f"replayed {rec.replayed_tokens} tokens" if rec else "; NO RECOVERY RECORD"))
        return {"killed_after_total_tokens": at_total, "restarted": restarted,
                "streams_resumed": resumed, "reconnect_attempts": attempts, "match": m,
                "epoch_before": before_epoch,
                "epoch_after": status.epoch,
                "max_client_gap_s": max(s.max_gap_s for s in streams),
                "recovery": recovery_dict(rec) if rec else None}


def proxy_config(base: Path, out: Path, seed: int) -> Path:
    data = tomllib.loads(base.read_text())
    stages = [w["id"] for w in data["workers"] if w["role"] == "stage"]
    data["proxy"] = {"targets": stages + ["coordinator"], "port_offset": 10,
                     "delay_ms": 2.0, "jitter_ms": 1.0, "drop": 0.02,
                     "methods": ["Forward", "ReportTokens"], "seed": seed}
    data.setdefault("timing", {})["retry_after_s"] = 1.0
    out.write_text(cfg.to_toml(data))
    return out


def proxied_run(config_path: Path, log_dir: str, rows, golden, max_new) -> dict:
    with Cluster(config_path, log_dir=log_dir, quiet=True, restart=True,
                 strategy="A") as cluster:
        ready, crashed = cluster.wait_ready(900)
        if not ready:
            raise SystemExit(f"proxied cluster not ready (crashed: {crashed}); "
                             f"see {cluster.log_dir}")
        stub = stub_for(cluster.address)
        start = time.monotonic()
        streams = run_streams([Stream(stub, r, max_new) for r in rows])
        took = time.monotonic() - start
        status = status_of(cluster)
    stats = json.loads((Path(log_dir) / "proxy_stats.json").read_text())
    dropped = sum(m["dropped"] for t in stats.values() for m in t.values())
    calls = sum(m["forwarded"] + m["dropped"] for t in stats.values() for m in t.values())
    m = match(golden, streams)
    c = status.counters
    print(f"  {dropped} of {calls} calls dropped: {m['exact_matches']}/{m['prompts']} exact, "
          f"errors {len(m['errors'])}, {c['retries']} micro-batches resent, "
          f"{c['duplicates_rejected']} repeated results refused, "
          f"{len(status.recoveries)} reconfigurations, {took:.1f}s")
    return {"dropped": dropped, "calls": calls, "match": m, "retries": c["retries"],
            "duplicates_rejected": c["duplicates_rejected"],
            "reconfigurations": len(status.recoveries), "seconds": round(took, 1),
            "proxy_stats": stats}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/qwen1.5b.toml")
    parser.add_argument("--golden", default=None, help="golden .jsonl (default: by GPU type)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--trials", type=int, default=4, help="kill trials per strategy")
    parser.add_argument("--strategies", default="ABC")
    parser.add_argument("--wal-dir", default=os.environ.get("RELAYLM_WAL_DIR", ""),
                        help="where the coordinator's log goes (default: the log dir)")
    parser.add_argument("--out", default="results/phase3")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = cfg.load(config_path)
    gpath = golden_path(config, args.golden)
    rows, golden, max_new = load_golden(gpath)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    t, r = config.timing, config.recovery
    result = {"host": socket.gethostname(), "gpu": first_gpu_name() or "cpu",
              "model": config.model.name, "golden": str(gpath), "max_new_tokens": max_new,
              "seed": args.seed, "checkpoint_interval": r.checkpoint_interval,
              "timing": {"heartbeat_s": t.heartbeat_interval_s, "lease_s": t.lease_s,
                         "safety_margin_s": t.safety_margin_s},
              "replay": config.scheduler.replay, "created": stamp, "strategies": {}}
    print(f"{config.model.name}: golden {gpath} ({len(rows)} prompts, {max_new} new tokens), "
          f"seed {args.seed}, lease {t.lease_s}s + {t.safety_margin_s}s, checkpoint every "
          f"{r.checkpoint_interval} steps")

    for strategy in args.strategies:
        log_dir = Path(f"logs/phase3/{stamp}/{strategy}")
        wal = None
        if strategy == "C":
            wal_dir = Path(args.wal_dir) / stamp if args.wal_dir else log_dir
            wal = str(wal_dir / "coordinator.wal")
        print(f"\nstrategy {strategy}" + (" (with a write-ahead log)" if wal else ""))
        with Cluster(config_path, log_dir=log_dir, quiet=True, restart=True,
                     strategy=strategy, wal=wal) as cluster:
            ready, crashed = cluster.wait_ready(900)
            if not ready:
                raise SystemExit(f"cluster not ready (crashed: {crashed}); see {log_dir}")
            run = StrategyRun(cluster, rows, golden, max_new, FaultPlan(args.seed))
            res = {"kill_one_at_a_time": run.kill_one_at_a_time(args.trials),
                   "kill_batched": run.kill_batched()}
            if strategy == "C":
                print("  coordinator crash")
                res["kill_coordinator"] = run.kill_coordinator()
            res["restarts"] = cluster.restarts
            s = run.status()
            res["final_status"] = {"epoch": s.epoch, "pipeline": list(s.pipeline),
                                   "standby": s.standby, "counters": dict(s.counters)}
            result["strategies"][strategy] = res

    print("\ndelay/drop proxy")
    pconf = proxy_config(config_path, Path(f"logs/phase3/{stamp}-proxy.toml"), args.seed)
    result["proxy"] = proxied_run(pconf, f"logs/phase3/{stamp}/proxy", rows, golden, max_new)

    strat = result["strategies"]

    def replayed(s):
        return sum(k["recovery"]["replayed_tokens"] for k in strat[s]["kill_one_at_a_time"]
                   if k["recovery"])

    checks = {
        "kills_exact": all(k["exact"] and k["recovery"] for s in strat.values()
                           for k in s["kill_one_at_a_time"]),
        "batched_clean": all(not s["kill_batched"]["match"]["errors"]
                             and s["kill_batched"]["recovery"] for s in strat.values()),
        "checkpoints_cut_replay": all(replayed(s) < replayed("A") for s in "BC"
                                      if s in strat and "A" in strat),
        "coordinator_restart_exact": "C" not in strat or (
            strat["C"]["kill_coordinator"]["restarted"]
            and strat["C"]["kill_coordinator"]["match"]["exact_matches"]
            == strat["C"]["kill_coordinator"]["match"]["prompts"]),
        "proxy_exact": result["proxy"]["match"]["exact_matches"]
        == result["proxy"]["match"]["prompts"] and not result["proxy"]["match"]["errors"],
    }
    result["checks"] = checks
    result["pass"] = all(checks.values())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_tag = config.model.name.split("/")[-1].lower()
    path = out / (f"{result['host'].split('.')[0]}_{device_tag_from_name(result['gpu'])}"
                  f"_{model_tag}.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nchecks: {checks}\nresults: {path}")
    print("PHASE 3 GATE:", "PASS" if result["pass"] else "FAIL")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    code = main()
    # Exit at once: results are written, the clusters stopped. A gRPC thread left behind
    # once kept a finished run alive until its time limit (holding the GPU node).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
