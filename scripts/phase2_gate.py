"""Phase 2 gate: killing a stage mid-generation doesn't change the output, and a zombie is
fenced.

    python scripts/phase2_gate.py --config configs/local.toml [--seed 1] [--trials 6]

One node, 3 stages plus the standby. The launcher restarts any worker that exits, so a
killed or fenced worker comes back as a spare for the next fault. Every choice of victim
and injection point comes from --seed.

  1. kill -9, one request at a time: a seeded stage is killed after a seeded number of
     tokens of a golden prompt. The output must match golden exactly.
  2. kill -9 with all golden prompts at once. Match rate is reported (batching may change
     rounding; see the plan's correction 1).
  3. A pause (SIGSTOP/SIGCONT) shorter than the lease: no recovery, output exact.
  4. Zombie: all golden prompts at once, a stage is paused until it has been replaced,
     then resumed. Its heartbeat must be rejected (it exits with code 3), every stream
     must stay in order without repeats, and nothing it sends may be accepted.
Pass = every trial in 1 exact, 3 exact without recovery, 4 fenced with clean streams.
"""

from __future__ import annotations

import argparse
import json
import signal
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relaylm import config as cfg  # noqa: E402
from relaylm.client import generate, stub_for  # noqa: E402
from relaylm.correctness import compare, summarize  # noqa: E402
from relaylm.faults import FaultPlan  # noqa: E402
from relaylm.gpu import device_tag_from_name, first_gpu_name  # noqa: E402
from relaylm.launch import Cluster, query_status  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase1_gate import golden_path, load_golden  # noqa: E402


def wait_for(predicate, timeout_s: float, interval: float = 0.2) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def settled(address: str, workers: int, dead: set) -> bool:
    """Every worker is up as a live incarnation, so the next fault has a spare. A killed
    worker whose lease hasn't run out yet still shows as alive: `dead` names those."""
    s = query_status(address)
    return len(s.workers) == workers and all(
        w.state == "alive" and (w.worker_id, w.incarnation) not in dead for w in s.workers)


def incarnation(status, worker_id: str) -> int:
    return next(w.incarnation for w in status.workers if w.worker_id == worker_id)


def recovery_dict(r) -> dict:
    return {"epoch": r.epoch, "reason": r.reason, "replaced": list(r.replaced),
            "detect_s": round(r.detect_s, 3), "wait_s": round(r.wait_s, 3),
            "reconfigure_s": round(r.reconfigure_s, 3),
            "catch_up_s": round(r.catch_up_s, 3), "caught_up": r.caught_up,
            "replayed_requests": r.replayed_requests, "replayed_tokens": r.replayed_tokens,
            "replay_mismatches": r.replay_mismatches, "strategy": r.strategy,
            "kept_tokens": r.kept_tokens, "checkpoint_query_s": round(r.checkpoint_query_s, 3),
            "planned": r.planned}


class Stream:
    """One generation with per-token arrival times and an optional fault trigger."""

    def __init__(self, stub, row, max_new, trigger=None):
        self.stub, self.row, self.max_new, self.trigger = stub, row, max_new, trigger
        self.times: list[float] = []
        self.result = None
        self.error = ""

    def on_token(self, event):
        self.times.append(time.perf_counter())
        if self.trigger:
            self.trigger(event)

    def run(self):
        try:
            self.result = generate(self.stub, prompt_token_ids=self.row["prompt_token_ids"],
                                   max_new_tokens=self.max_new, timeout=600,
                                   on_token=self.on_token)
            if self.result.finish_reason not in ("eos", "length"):
                self.error = f"{self.result.finish_reason}: {self.result.error}"
        except Exception as e:              # out-of-order token, RPC failure, ...
            self.error = f"{type(e).__name__}: {e}"
        return self

    @property
    def tokens(self) -> list[int]:
        return self.result.token_ids if self.result else []

    @property
    def max_gap_s(self) -> float:
        gaps = [b - a for a, b in zip(self.times, self.times[1:])]
        return round(max(gaps), 3) if gaps else 0.0


def run_streams(streams: list[Stream]) -> list[Stream]:
    with ThreadPoolExecutor(len(streams)) as pool:
        return list(pool.map(lambda s: s.run(), streams))


def match(golden: dict, streams: list[Stream]) -> dict:
    outputs = {s.row["id"]: s.tokens for s in streams}
    s = summarize(compare({k: golden[k] for k in outputs}, outputs))
    s["errors"] = [st.error for st in streams if st.error]
    return s


class Gate:
    def __init__(self, cluster: Cluster, rows, golden, max_new, plan: FaultPlan):
        self.cluster, self.rows, self.golden, self.max_new = cluster, rows, golden, max_new
        self.plan = plan
        self.stub = stub_for(cluster.address)
        self.timing = cluster.config.timing
        self.dead: set[tuple[str, int]] = set()

    def status(self):
        return query_status(self.cluster.address)

    def doomed(self, status, victim: str) -> None:
        """The victim's current incarnation is about to be killed (or fenced)."""
        self.dead.add((victim, incarnation(status, victim)))

    def wait_for_spare(self, timeout_s=300) -> None:
        n = len(self.cluster.config.workers)
        if not wait_for(lambda: settled(self.cluster.address, n, self.dead), timeout_s, 0.25):
            raise SystemExit(f"workers did not all come back within {timeout_s}s; "
                             f"see {self.cluster.log_dir}")

    def new_recovery(self, before: int):
        status = self.status()
        recs = list(status.recoveries)[before:]
        if not recs:
            return None
        wait_for(lambda: self.status().recoveries[-1].caught_up, 60)
        return self.status().recoveries[-1]

    # ------------------------------------------------------------------ steps

    def kill_one_at_a_time(self, trials: int) -> list[dict]:
        candidates = [r for r in self.rows if len(self.golden[r["id"]]) >= 3]
        out = []
        for i, row in enumerate(self.plan.sample(candidates, min(trials, len(candidates)))):
            self.wait_for_spare()
            status = self.status()
            victim = self.plan.victim(list(status.pipeline))
            self.doomed(status, victim)
            at = self.plan.after_tokens(1, len(self.golden[row["id"]]) - 2)
            before = len(status.recoveries)
            killed = []

            def trigger(event, victim=victim, at=at):
                if event.step == at and not killed:
                    killed.append(time.perf_counter())
                    self.cluster.signal(victim, signal.SIGKILL)

            s = Stream(self.stub, row, self.max_new, trigger).run()
            rec = self.new_recovery(before)
            exact = s.tokens == self.golden[row["id"]] and not s.error
            trial = {"prompt": row["id"], "victim": victim, "killed_after_tokens": at,
                     "exact": exact, "error": s.error, "client_max_gap_s": s.max_gap_s,
                     "recovery": recovery_dict(rec) if rec else None}
            out.append(trial)
            print(f"  trial {i + 1}: kill {victim:<8} after {at:>2} tokens of {row['id']:<10} "
                  f"{'exact' if exact else 'MISMATCH ' + s.error}; stall {s.max_gap_s:.2f}s"
                  + (f" (detect {rec.detect_s:.2f}s, wait {rec.wait_s:.2f}s, reconfigure "
                     f"{rec.reconfigure_s:.2f}s, replay {rec.catch_up_s:.2f}s for "
                     f"{rec.replayed_tokens} tokens) -> {', '.join(rec.replaced) or 'same workers'}"
                     if rec else ", NO RECOVERY"))
        return out

    def kill_batched(self) -> dict:
        self.wait_for_spare()
        status = self.status()
        victim = self.plan.victim(list(status.pipeline))
        self.doomed(status, victim)
        at_total = self.plan.after_tokens(len(self.rows), len(self.rows) * 4)
        before = len(status.recoveries)
        lock, count, killed = threading.Lock(), [0], []

        def trigger(event):
            with lock:
                count[0] += 1
                if count[0] >= at_total and not killed:
                    killed.append(True)
                    self.cluster.signal(victim, signal.SIGKILL)

        streams = run_streams([Stream(self.stub, r, self.max_new, trigger) for r in self.rows])
        rec = self.new_recovery(before)
        m = match(self.golden, streams)
        print(f"  kill {victim} after {at_total} tokens in total: {m['exact_matches']}/"
              f"{m['prompts']} exact, token match {m['token_match_rate']:.3f}, "
              f"errors {len(m['errors'])}"
              + (f"; reconfigure {rec.reconfigure_s:.2f}s, replay {rec.catch_up_s:.2f}s "
                 f"({rec.replayed_requests} requests, {rec.replayed_tokens} tokens, "
                 f"{rec.replay_mismatches} mismatches)" if rec else "; NO RECOVERY"))
        return {"victim": victim, "killed_after_total_tokens": at_total, "match": m,
                "max_client_gap_s": max(s.max_gap_s for s in streams),
                "recovery": recovery_dict(rec) if rec else None}

    def short_pause(self) -> dict:
        self.wait_for_spare()
        status = self.status()
        victim = self.plan.victim(list(status.pipeline))
        pause_s = self.timing.lease_s / 2
        row = max(self.rows, key=lambda r: len(self.golden[r["id"]]))
        before_epoch, before = status.epoch, len(status.recoveries)

        def trigger(event):
            if event.step == 3:
                self.cluster.signal(victim, signal.SIGSTOP)
                threading.Timer(pause_s, self.cluster.signal, (victim, signal.SIGCONT)).start()

        s = Stream(self.stub, row, self.max_new, trigger).run()
        status = self.status()
        exact = s.tokens == self.golden[row["id"]] and not s.error
        no_recovery = status.epoch == before_epoch and len(status.recoveries) == before
        print(f"  pause {victim} for {pause_s:.2f}s (lease {self.timing.lease_s}s): "
              f"{'exact' if exact else 'MISMATCH'}, "
              f"{'no recovery' if no_recovery else 'RECOVERY HAPPENED'}, stall {s.max_gap_s:.2f}s")
        return {"victim": victim, "pause_s": pause_s, "exact": exact, "error": s.error,
                "no_recovery": no_recovery, "client_max_gap_s": s.max_gap_s}

    def zombie(self) -> dict:
        self.wait_for_spare()
        status = self.status()
        victim = self.plan.victim(list(status.pipeline))
        self.doomed(status, victim)
        at_total = self.plan.after_tokens(len(self.rows), len(self.rows) * 4)
        before_epoch, before = status.epoch, len(status.recoveries)
        restarts_before = len(self.cluster.restarts)
        log_file = self.cluster.log_dir / f"{victim}.log"
        log_start = log_file.stat().st_size
        lock, count, paused, resumed = threading.Lock(), [0], threading.Event(), []

        def trigger(event):
            with lock:
                count[0] += 1
                if count[0] >= at_total and not paused.is_set():
                    self.cluster.signal(victim, signal.SIGSTOP)
                    paused.set()

        def resume_after_replacement():
            paused.wait()
            t0 = time.monotonic()
            wait_for(lambda: self.status().epoch > before_epoch, 120)
            time.sleep(1.0)                    # let the new epoch make progress first
            resumed.append(round(time.monotonic() - t0, 2))
            self.cluster.signal(victim, signal.SIGCONT)

        threading.Thread(target=resume_after_replacement, daemon=True).start()
        streams = run_streams([Stream(self.stub, r, self.max_new, trigger) for r in self.rows])
        fenced = wait_for(lambda: (victim, 3) in self.cluster.restarts[restarts_before:], 60)
        status = self.status()
        rec = list(status.recoveries)[before] if len(status.recoveries) > before else None
        zombie_log = log_file.read_text()[log_start:]
        refused = zombie_log.count("refused downstream")
        m = match(self.golden, streams)
        clean = not m["errors"]
        print(f"  pause {victim} after {at_total} tokens, resumed {resumed[0] if resumed else '?'}"
              f"s later: {'fenced (exit 3)' if fenced else 'NOT FENCED'}, {refused} of its sends "
              f"refused, {status.counters['stale_rejected']} stale results refused in total, "
              f"heartbeats rejected {status.counters['heartbeats_rejected']}, "
              f"streams {'clean' if clean else 'ERRORS'}, {m['exact_matches']}/{m['prompts']} exact")
        return {"victim": victim, "paused_after_total_tokens": at_total,
                "resumed_after_s": resumed[0] if resumed else None, "fenced": fenced,
                "zombie_sends_refused": refused,
                "heartbeats_rejected": status.counters["heartbeats_rejected"],
                "stale_results_rejected": status.counters["stale_rejected"],
                "streams_clean": clean, "match": m,
                "recovery": recovery_dict(rec) if rec else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/local.toml")
    parser.add_argument("--golden", default=None, help="golden .jsonl (default: by GPU type)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--trials", type=int, default=6, help="kill trials at batch size 1")
    parser.add_argument("--out", default="results/phase2")
    args = parser.parse_args()

    config = cfg.load(args.config)
    gpath = golden_path(config, args.golden)
    rows, golden, max_new = load_golden(gpath)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    t = config.timing
    result = {"host": socket.gethostname(), "gpu": first_gpu_name() or "cpu",
              "golden": str(gpath), "max_new_tokens": max_new, "seed": args.seed,
              "timing": {"heartbeat_s": t.heartbeat_interval_s, "lease_s": t.lease_s,
                         "safety_margin_s": t.safety_margin_s},
              "replay": config.scheduler.replay, "created": stamp}
    print(f"golden {gpath} ({len(rows)} prompts, {max_new} new tokens), seed {args.seed}, "
          f"lease {t.lease_s}s + {t.safety_margin_s}s")

    with Cluster(args.config, log_dir=f"logs/phase2/{stamp}", quiet=True,
                 restart=True) as cluster:
        ready, crashed = cluster.wait_ready(600)
        if not ready:
            raise SystemExit(f"cluster not ready (crashed: {crashed}); see {cluster.log_dir}")
        gate = Gate(cluster, rows, golden, max_new, FaultPlan(args.seed))
        print("\n1. kill -9 a stage, one request at a time")
        result["kill_one_at_a_time"] = gate.kill_one_at_a_time(args.trials)
        print("\n2. kill -9 a stage, all prompts at once")
        result["kill_batched"] = gate.kill_batched()
        print("\n3. pause shorter than the lease")
        result["short_pause"] = gate.short_pause()
        print("\n4. zombie: pause past the lease, resume after replacement")
        result["zombie"] = gate.zombie()
        result["restarts"] = cluster.restarts
        result["final_status"] = {"epoch": gate.status().epoch,
                                  "pipeline": list(gate.status().pipeline),
                                  "counters": dict(gate.status().counters)}

    kills = result["kill_one_at_a_time"]
    z, sp = result["zombie"], result["short_pause"]
    result["pass"] = bool(
        kills and all(k["exact"] and k["recovery"] for k in kills)
        and sp["exact"] and sp["no_recovery"]
        and z["fenced"] and z["streams_clean"] and z["recovery"]
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{result['host'].split('.')[0]}_{device_tag_from_name(result['gpu'])}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nresults: {path}")
    print("PHASE 2 GATE:", "PASS" if result["pass"] else "FAIL")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
