"""Phase 4 experiments. Each writes CSV rows to results/experiments/<exp>/<host>_<gpu>.csv;
plots are made from those files only (scripts/plots.py).

    python scripts/experiments.py e1 --config configs/qwen1.5b.toml    # recovery keeps output
    python scripts/experiments.py e2 ...                               # checkpoint crossover
    python scripts/experiments.py e3 ...                               # fencing, delay/drop
    python scripts/experiments.py e4 ...                               # throughput, latency
    python scripts/experiments.py e5 ...                               # network cost

E1  Does recovery preserve output? Strategy A/B/C, batch 1 and 32, seeded victims and
    failure points, 3 seeds. Token match rate against golden, first divergent step.
E2  Where does checkpointing pay off? Context length, tokens generated before the
    failure, checkpoint interval k. Recovery time, recomputed tokens, steady-state
    slowdown against strategy A.
E3  Does fencing hold? Pauses below and above the lease; message delay and drop rates,
    also on heartbeats. Stale or repeated tokens accepted (target 0), time to detect.
E4  Does the pipeline scale? Micro-batches in flight, stage count, request rate; against
    a single process, static batching and one request at a time.
E5  What does the network cost? fp32 against fp16 activations (one node; see the plan's
    fallback without the two-node allocation): bytes per token, time per token, and the
    standby's checkpoint bandwidth.
E5n The same across two nodes: one 2-stage pipeline with its second stage, or its
    standby, on this node or on the other one, so only the network hop differs; plus
    kill -9 trials with the replacement on the other node.
E6  Does cost-model placement help on mixed GPUs? Four stages over two nodes with
    different GPUs: equal split, spec-sheet split, the profiled cost-model split, and the
    same model calibrated on one run of the equal split (relaylm/placement.py).
    Slowest-stage time, throughput, token match rate.

E5n and E6 run on two machines: this script on the head (coordinator, its stages) and
`python -m relaylm.twonode agent` on the tail, meeting in --peer-dir (slurm/twonode.sh).
"""

from __future__ import annotations

import argparse
import os
import csv
import itertools
import json
import random
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import tomllib
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relaylm import config as cfg  # noqa: E402
from relaylm.bench import run_load, run_open_loop  # noqa: E402
from relaylm.client import stub_for  # noqa: E402
from relaylm.correctness import compare, summarize as match_summary  # noqa: E402
from relaylm.faults import FaultPlan  # noqa: E402
from relaylm.gpu import device_tag_from_name, first_gpu_name  # noqa: E402
from relaylm import placement  # noqa: E402
from relaylm.launch import Cluster, local_names, standby_ready  # noqa: E402
from relaylm.model.spec import ModelSpec, resolve_model_dir  # noqa: E402
from relaylm.twonode import Agent, Peer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase1_gate import golden_path, load_golden  # noqa: E402
from phase2_gate import Stream, incarnation, run_streams, wait_for  # noqa: E402
from phase3_gate import status_of  # noqa: E402

STAMP = datetime.now().strftime("%Y%m%d-%H%M%S")
HOST = socket.gethostname().split(".")[0]
GPU = first_gpu_name() or "cpu"


# ---------------------------------------------------------------------- output

class Csv:
    """Appends rows to results/experiments/<exp>/<host>_<gpu>.csv."""

    def __init__(self, exp: str, out: str):
        self.path = Path(out) / exp / f"{HOST}_{device_tag_from_name(GPU)}.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        row = {"run": STAMP, "host": HOST, "gpu": GPU, **row}
        new = not self.path.exists()
        if not new:
            with open(self.path) as f:
                header = next(csv.reader(f))
            if header != list(row):        # columns changed: start a new file
                self.path = self.path.with_name(f"{self.path.stem}_{STAMP}.csv")
                new = True
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


# ---------------------------------------------------------------------- configs

def derive(base: Path, name: str, stages: int | None = None, **sections) -> Path:
    """A copy of the base config with some sections changed (and optionally a different
    number of stages, layers split evenly), written next to the experiment logs."""
    data = tomllib.loads(base.read_text())
    if stages is not None:
        model = data["model"]
        spec = ModelSpec.from_dir(resolve_model_dir(model["name"], model.get("revision", "main"),
                                                    weights=False))
        workers = [w for w in data["workers"] if w["role"] == "stage"]
        standby = [w for w in data["workers"] if w["role"] == "standby"]
        if stages != len(workers):
            n = spec.num_layers
            cuts = [round(i * n / stages) for i in range(stages + 1)]
            template = workers[0]
            workers = [{**template, "id": f"stage{i}", "port": template["port"] + i, "gpu": i,
                        "layers": [cuts[i], cuts[i + 1]]} for i in range(stages)]
        data["workers"] = workers + standby
    return write_config(data, name, sections)


def write_config(data: dict, name: str, sections: dict) -> Path:
    for section, values in sections.items():
        if values is None:
            data.pop(section, None)
        else:
            data[section] = {**data.get(section, {}), **values}
    path = Path(f"logs/experiments/{STAMP}/{name}.toml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cfg.to_toml(data))
    cfg.load(path)      # validate
    return path


def layout(base: Path, name: str, workers: list[tuple], **sections) -> Path:
    """A copy of the base config with the coordinator on this machine and exactly these
    workers: (id, role, host, gpu, layers or None), gpu counted on that host."""
    data = tomllib.loads(base.read_text())
    port = int(data["coordinator"]["port"])
    data["coordinator"] = {**data["coordinator"], "host": HOST}
    data["workers"] = [{"id": wid, "role": role, "host": host, "port": port + 1 + i, "gpu": gpu,
                        **({"layers": list(layers)} if layers else {})}
                       for i, (wid, role, host, gpu, layers) in enumerate(workers)]
    return write_config(data, name, sections)


class NotReady(SystemExit):
    def __init__(self, message: str, fenced: list):
        super().__init__(message)
        self.fenced = fenced


class Session:
    """A cluster for one configuration, with the helpers every experiment needs."""

    def __init__(self, config: Path, name: str, strategy: str | None = None,
                 interval: int | None = None, restart: bool = True,
                 ready_timeout_s: float = 900, peer: Peer | None = None):
        self.name = name
        self.ready_timeout_s = ready_timeout_s
        self.config_path = config
        self.strategy, self.interval, self.restart = strategy, interval, restart
        # With a peer, this machine starts only its own processes; the peer the rest.
        self.peer = peer
        self.cluster = Cluster(config, log_dir=f"logs/experiments/{STAMP}/{name}", quiet=True,
                               restart=restart, strategy=strategy,
                               checkpoint_interval=interval,
                               only_hosts=local_names() if peer else None)
        self.dead: set[tuple[str, int]] = set()

    def __enter__(self) -> "Session":
        self.cluster.start()
        if self.peer:
            try:
                self.peer.start(self.config_path, self.cluster.log_dir / "tail", self.strategy,
                                self.interval, self.restart, hosts=[self.peer.host])
            except BaseException:
                # __exit__ does not run when __enter__ raises: stop what already started,
                # or its processes keep their ports and the next session cannot bind them.
                self.stop()
                raise
        ready, crashed = self.cluster.wait_ready(self.ready_timeout_s)
        if not ready:
            fenced = self.fenced()
            self.stop()
            raise NotReady(f"{self.name}: not ready (crashed {crashed}); "
                           f"see {self.cluster.log_dir}", fenced)
        self.stub = stub_for(self.cluster.address)
        self.config = self.cluster.config
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def stop(self) -> None:
        if self.peer:
            try:
                self.peer.stop()
            except (OSError, EOFError, RuntimeError) as e:
                print(f"{self.name}: stopping the tail failed: {e}", flush=True)
        self.cluster.stop()

    def signal(self, name: str, sig: int) -> int:
        """Signal a process of this cluster on whichever machine it runs."""
        if name in self.cluster.procs:
            return self.cluster.signal(name, sig)
        if self.peer:
            return self.peer.signal(name, sig)
        raise KeyError(name)

    def status(self):
        return status_of(self.cluster)

    def fenced(self) -> list[str]:
        """Workers that exited because the coordinator declared them failed."""
        restarts = list(self.cluster.restarts)
        if self.peer:
            try:
                restarts += [tuple(r) for r in self.peer.restarts()]
            except (OSError, EOFError, RuntimeError):
                pass
        return [n for n, code in restarts if code == cfg.EXIT_FENCED]

    def settled(self) -> bool:
        s = self.status()
        ok = len(s.workers) == len(self.config.workers) and not s.recovering and all(
            w.state == "alive" and (w.worker_id, w.incarnation) not in self.dead
            for w in s.workers)
        return ok and standby_ready(s, self.config)

    def settle(self, timeout_s: float = 300) -> None:
        def quiet():
            if not self.settled():
                return False
            time.sleep(0.5)
            return self.settled()

        if not wait_for(quiet, timeout_s, 0.25):
            raise SystemExit(f"{self.name}: did not settle; see {self.cluster.log_dir}")

    def doom(self, victim: str) -> None:
        self.dead.add((victim, incarnation(self.status(), victim)))

    def recovery_after(self, before: int):
        def find():
            return next((r for r in list(self.status().recoveries)[before:]
                         if not r.planned), None)
        if not wait_for(lambda: find() is not None, 30):
            return None
        wait_for(lambda: find().caught_up, 120)
        return find()

    def worker_stats(self) -> dict[str, dict[str, float]]:
        return {w.worker_id: dict(w.stats) for w in self.status().workers}


def recovery_cols(rec) -> dict:
    keys = ["detect_s", "wait_s", "reconfigure_s", "catch_up_s", "checkpoint_query_s",
            "kept_tokens", "replayed_tokens", "replayed_requests", "replay_mismatches"]
    if rec is None:
        return {k: "" for k in keys} | {"replaced": "", "recovered": False}
    return {k: round(getattr(rec, k), 4) if isinstance(getattr(rec, k), float)
            else getattr(rec, k) for k in keys} | {"replaced": " ".join(rec.replaced),
                                                     "recovered": True}


def first_divergence(expected: list[int], got: list[int]) -> int:
    """1-based step of the first differing token; 0 if identical."""
    for i, (a, b) in enumerate(zip(expected, got)):
        if a != b:
            return i + 1
    return 0 if len(expected) == len(got) else min(len(expected), len(got)) + 1


def kill_at(session: Session, victim: str, total_tokens: int):
    """A token callback that kill -9s `victim` once `total_tokens` tokens have arrived
    (counted over every stream sharing it)."""
    lock, count, fired = threading.Lock(), [0], []

    def trigger(event):
        with lock:
            count[0] += 1
            if count[0] >= total_tokens and not fired:
                fired.append(time.perf_counter())
                session.signal(victim, signal.SIGKILL)

    trigger.fired = fired
    return trigger


# ---------------------------------------------------------------------- E1

def e1(args) -> None:
    out = Csv("e1", args.out)
    rows, golden, max_new = load_golden(golden_path(cfg.load(args.config), args.golden))
    long_rows = [r for r in rows if len(golden[r["id"]]) >= 16]
    for strategy in args.strategies:
        with Session(Path(args.config), f"e1-{strategy}", strategy, args.k) as s:
            for seed in args.seeds:
                plan = FaultPlan(seed)
                for batch in args.batches:
                    for trial in range(args.trials):
                        s.settle()
                        victim = plan.victim(list(s.status().pipeline))
                        s.doom(victim)
                        before = len(s.status().recoveries)
                        if batch == 1:
                            row = plan.sample(long_rows, 1)[0]
                            at = plan.after_tokens(4, len(golden[row["id"]]) - 4)
                            batch_rows = [row]
                        else:
                            batch_rows = [rows[i % len(rows)] for i in range(batch)]
                            at = plan.after_tokens(batch * 4, batch * 24)
                        trigger = kill_at(s, victim, at)
                        streams = run_streams([Stream(s.stub, r, max_new, trigger)
                                               for r in batch_rows])
                        rec = s.recovery_after(before)
                        exp = [golden[r["id"]] for r in batch_rows]
                        got = [st.tokens for st in streams]
                        divs = [first_divergence(e, g) for e, g in zip(exp, got)]
                        matched = sum(sum(a == b for a, b in zip(e, g)) for e, g in zip(exp, got))
                        total = sum(max(len(e), len(g)) for e, g in zip(exp, got))
                        r = {"strategy": strategy, "k": s.config.recovery.checkpoint_interval if strategy != "A" else "",
                             "batch": batch, "seed": seed, "trial": trial, "victim": victim,
                             "kill_after_tokens": at, "requests": batch,
                             "exact_requests": sum(d == 0 for d in divs),
                             "token_match_rate": round(matched / total, 5) if total else 1.0,
                             "first_divergence": min([d for d in divs if d] or [0]),
                             "client_errors": sum(bool(st.error) for st in streams),
                             "client_max_gap_s": max(st.max_gap_s for st in streams),
                             **recovery_cols(rec)}
                        out.add(r)
                        print(f"e1 {strategy} b{batch} seed {seed} #{trial}: kill {victim} after "
                              f"{at}: {r['exact_requests']}/{batch} exact, stall "
                              f"{r['client_max_gap_s']}s, kept {r['kept_tokens']}, replayed "
                              f"{r['replayed_tokens']}", flush=True)


# ---------------------------------------------------------------------- E2

def long_prompts(rows, length: int, n: int, seed: int) -> list[list[int]]:
    """n prompts of exactly `length` tokens, made of golden prompt text (so the model
    sees language, not noise)."""
    pool = [t for r in rows for t in r["prompt_token_ids"]]
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        start = rng.randrange(len(pool))
        out.append([pool[(start + i) % len(pool)] for i in range(length)])
    return out


def e2(args) -> None:
    out = Csv("e2", args.out)
    rows, _, _ = load_golden(golden_path(cfg.load(args.config), args.golden))
    for spec in args.configs:                 # e.g. A, B4, C4, C1, C16
        strategy, k = spec[0], int(spec[1:] or 0) or None
        name = f"e2-{spec}"
        with Session(Path(args.config), name, strategy, k) as s:
            for length in args.contexts:
                prompts = long_prompts(rows, length, args.requests, seed=length)
                ids = [{"id": f"L{length}-{i}", "prompt_token_ids": p}
                       for i, p in enumerate(prompts)]
                for rep in range(args.rep_start, args.rep_start + args.reps):
                    # Steady state, no failure: the reference outputs and the throughput.
                    s.settle()
                    before_stats = s.worker_stats()
                    start = time.perf_counter()
                    ref = run_streams([Stream(s.stub, r, args.max_new) for r in ids])
                    took = time.perf_counter() - start
                    after_stats = s.worker_stats()
                    tokens = sum(len(st.tokens) for st in ref)
                    ckpt = sum(after_stats[w].get("checkpoint_bytes", 0)
                               - before_stats.get(w, {}).get("checkpoint_bytes", 0)
                               for w in after_stats)
                    out.add({"kind": "steady", "rep": rep, "config": spec, "strategy": strategy,
                             "k": s.config.recovery.checkpoint_interval if strategy != "A" else "", "context": length,
                             "requests": args.requests, "fail_at": "", "seconds": round(took, 3),
                             "tokens": tokens, "throughput_tok_s": round(tokens / took, 2),
                             "checkpoint_mb": round(ckpt / 2**20, 2), "exact_requests": "", "killed": "",
                             "client_max_gap_s": max(st.max_gap_s for st in ref),
                             **recovery_cols(None)})
                    print(f"e2 {spec} L{length}: steady {tokens / took:.1f} tok/s, checkpoints "
                          f"{ckpt / 2**20:.1f} MB", flush=True)
                    for fail_at in args.fail_at:
                        if fail_at >= args.max_new - 2:
                            continue
                        plan = FaultPlan(100000 * rep + length * 1000 + fail_at)
                        s.settle()
                        victim = plan.victim(list(s.status().pipeline))
                        s.doom(victim)
                        before = len(s.status().recoveries)
                        lock, fired = threading.Lock(), []

                        def trigger(event, victim=victim, fail_at=fail_at):
                            with lock:
                                if event.step == fail_at and not fired:
                                    fired.append(True)
                                    s.cluster.signal(victim, signal.SIGKILL)

                        streams = [Stream(s.stub, r, args.max_new, trigger)
                                   for r in ids]
                        run_streams(streams)
                        # No kill if every request ended (end of sequence) before fail_at.
                        rec = s.recovery_after(before) if fired else None
                        if not fired:
                            s.dead.discard((victim, incarnation(s.status(), victim)))
                        exact = sum(st.tokens == r.tokens for st, r in zip(streams, ref))
                        out.add({"kind": "fault", "rep": rep, "config": spec, "strategy": strategy,
                                 "k": s.config.recovery.checkpoint_interval if strategy != "A" else "", "context": length,
                                 "requests": args.requests, "fail_at": fail_at, "seconds": "",
                                 "tokens": "", "throughput_tok_s": "", "checkpoint_mb": "",
                                 "exact_requests": exact, "killed": bool(fired),
                                 "client_max_gap_s": max(st.max_gap_s for st in streams),
                                 **recovery_cols(rec)})
                        if not fired:
                            print(f"e2 {spec} L{length} fail@{fail_at}: no kill, every request "
                                  f"ended within {max(len(st.tokens) for st in streams)} tokens",
                                  flush=True)
                            continue
                        print(f"e2 {spec} L{length} fail@{fail_at}: kill {victim}, stall "
                              f"{max(st.max_gap_s for st in streams):.2f}s, kept "
                              f"{rec.kept_tokens if rec else '?'}, replayed "
                              f"{rec.replayed_tokens if rec else '?'}, {exact}/{len(ids)} same as "
                              f"no failure", flush=True)


# ---------------------------------------------------------------------- E3

def e3_pauses(args, out, base, rows, golden, max_new, t) -> None:
    """E3 part 1: a stage paused (SIGSTOP) for less and more than the lease."""
    with Session(base, "e3-pause", "A") as s:
        row = max(rows, key=lambda r: len(golden[r["id"]]))
        for pause in args.pauses:
            for rep in range(args.repeats):
                s.settle()
                before_status = s.status()
                pipeline = list(before_status.pipeline)
                victim = "stage1" if "stage1" in pipeline else pipeline[1]
                victim_inc = incarnation(before_status, victim)
                before = len(before_status.recoveries)
                stale_before = before_status.counters.get("stale_rejected", 0)
                resumed = []

                def trigger(event, victim=victim, pause=pause):
                    if event.step == 5 and not resumed:
                        resumed.append(True)
                        s.cluster.signal(victim, signal.SIGSTOP)
                        threading.Timer(pause, s.cluster.signal,
                                        (victim, signal.SIGCONT)).start()

                started = time.perf_counter()
                st = Stream(s.stub, row, max_new, trigger).run()
                time.sleep(max(0.0, pause + 1.0 - (time.perf_counter() - started)))
                recs = [r for r in s.status().recoveries[before:] if not r.planned]
                recovered = bool(recs)
                rec = s.recovery_after(before) if recovered else None
                status = s.status()
                if recovered:            # fenced: it exits and comes back as a new process
                    s.dead.add((victim, victim_inc))
                out.add({"test": "pause", "pause_s": pause, "rep": rep, "drop": "",
                         "delay_ms": "", "methods": "",
                         "lease_s": t.lease_s, "margin_s": t.safety_margin_s,
                         "recovered": recovered,
                         "detect_s": round(rec.detect_s, 3) if rec else "",
                         "exact_requests": int(st.tokens == golden[row["id"]] and not st.error),
                         "requests": 1, "client_errors": int(bool(st.error)),
                         "stale_rejected": status.counters.get("stale_rejected", 0) - stale_before,
                         "retries": "", "duplicates_rejected": "", "repeats": "",
                         "false_failures": "", "throughput_tok_s": "",
                         "client_max_gap_s": st.max_gap_s})
                print(f"e3 pause {pause}s: {'recovered' if recovered else 'no recovery'}"
                      + (f" (detect {rec.detect_s:.2f}s)" if rec else "")
                      + f", stall {st.max_gap_s:.2f}s, "
                      f"{'exact' if st.tokens == golden[row['id']] else 'MISMATCH'}", flush=True)


def e3(args) -> None:
    out = Csv("e3", args.out)
    base = Path(args.config)
    rows, golden, max_new = load_golden(golden_path(cfg.load(base), args.golden))
    t = cfg.load(base).timing

    # 1. Pauses below and above the lease.
    if args.pauses:
        e3_pauses(args, out, base, rows, golden, max_new, t)

    # 2. Delayed and dropped pipeline messages.
    for drop in args.drops:
        for delay in args.delays:
            stages = [w.id for w in cfg.load(base).stages]
            conf = derive(base, f"e3-drop{drop}-delay{delay}",
                          proxy={"targets": stages + ["coordinator"], "port_offset": 10,
                                 "delay_ms": float(delay), "jitter_ms": float(delay) / 2,
                                 "drop": float(drop), "methods": ["Forward", "ReportTokens"],
                                 "seed": 1},
                          timing={"retry_after_s": 1.0})
            with Session(conf, f"e3-drop{drop}-delay{delay}", "A") as s:
                start = time.perf_counter()
                streams = run_streams([Stream(s.stub, r, max_new) for r in rows])
                took = time.perf_counter() - start
                status = s.status()
                m = match_summary(compare(golden, {st.row["id"]: st.tokens for st in streams}))
                repeats = sum(w.get("repeats", 0) for w in s.worker_stats().values())
                tokens = sum(len(st.tokens) for st in streams)
                out.add({"test": "drop", "pause_s": "", "rep": 0, "drop": drop,
                         "delay_ms": delay, "methods": "Forward ReportTokens",
                         "lease_s": t.lease_s, "margin_s": t.safety_margin_s,
                         "recovered": len(status.recoveries) > 0, "detect_s": "",
                         "exact_requests": m["exact_matches"], "requests": m["prompts"],
                         "client_errors": sum(bool(st.error) for st in streams),
                         "stale_rejected": status.counters.get("stale_rejected", 0),
                         "retries": status.counters.get("retries", 0),
                         "duplicates_rejected": status.counters.get("duplicates_rejected", 0),
                         "repeats": int(repeats), "false_failures": "",
                         "throughput_tok_s": round(tokens / took, 2),
                         "client_max_gap_s": max(st.max_gap_s for st in streams)})
                print(f"e3 drop {drop} delay {delay}ms: {m['exact_matches']}/{m['prompts']} "
                      f"exact, {status.counters.get('retries', 0)} resent, "
                      f"{tokens / took:.1f} tok/s", flush=True)

    # 3. Lost heartbeats: false failure declarations. Every worker the coordinator
    # declares failed exits and is restarted (nothing is killed here, so each one is a
    # false suspicion); only those in the pipeline cause a recovery. With heavy loss the
    # cluster may never have every worker up at once: that is recorded, not fatal.
    for drop in args.heartbeat_drops:
        name = f"e3-hb{drop}"
        conf = derive(base, name,
                      proxy={"targets": ["coordinator"], "port_offset": 10, "drop": float(drop),
                             "methods": ["Heartbeat"], "seed": 2})
        row = {"test": "heartbeat-drop", "pause_s": "", "rep": 0, "drop": drop,
               "delay_ms": "", "methods": "Heartbeat", "lease_s": t.lease_s,
               "margin_s": t.safety_margin_s}
        try:
            session = Session(conf, name, "A", ready_timeout_s=args.heartbeat_ready_s)
            s = session.__enter__()
        except NotReady as e:
            out.add({**row, "recovered": "", "detect_s": "", "exact_requests": 0,
                     "requests": 0, "client_errors": 0, "stale_rejected": "", "retries": "",
                     "duplicates_rejected": "", "repeats": "",
                     "false_failures": len(e.fenced), "throughput_tok_s": 0.0,
                     "client_max_gap_s": ""})
            print(f"e3 heartbeat drop {drop}: never had every worker up within "
                  f"{args.heartbeat_ready_s:.0f}s ({len(e.fenced)} false failures)", flush=True)
            continue
        try:
            fenced_before = len(s.fenced())
            recoveries_before = len(s.status().recoveries)
            start = time.perf_counter()
            streams = []
            while time.perf_counter() - start < args.heartbeat_seconds:
                streams += run_streams([Stream(s.stub, r, max_new) for r in rows[:4]])
            took = time.perf_counter() - start
            status = s.status()
            false = len(s.fenced()) - fenced_before
            recoveries = [r for r in list(status.recoveries)[recoveries_before:]
                          if "lease expired" in r.reason]
            ok = sum(st.tokens == golden[st.row["id"]] and not st.error for st in streams)
            tokens = sum(len(st.tokens) for st in streams)
            out.add({**row, "recovered": len(recoveries), "detect_s": "",
                     "exact_requests": ok, "requests": len(streams),
                     "client_errors": sum(bool(st.error) for st in streams),
                     "stale_rejected": status.counters.get("stale_rejected", 0),
                     "retries": "", "duplicates_rejected": "", "repeats": "",
                     "false_failures": false, "throughput_tok_s": round(tokens / took, 2),
                     "client_max_gap_s": max(st.max_gap_s for st in streams)})
            print(f"e3 heartbeat drop {drop}: {false} false failures ({len(recoveries)} "
                  f"recoveries), {ok}/{len(streams)} exact, {tokens / took:.1f} tok/s",
                  flush=True)
        finally:
            session.__exit__(None, None, None)


# ---------------------------------------------------------------------- E4

def e4(args) -> None:
    out = Csv("e4", args.out)
    base = Path(args.config)
    rows, _, _ = load_golden(golden_path(cfg.load(base), args.golden))
    prompts = [rows[i % len(rows)]["prompt_token_ids"] for i in range(args.requests)]
    setups = []
    for n in args.stages:
        for mb in args.microbatches:
            if n == 1 and mb > 1:
                continue
            setups.append((f"{n}stage-mb{mb}", n, {"microbatches": mb}))
    setups.append(("3stage-static", 3, {"batching": "static"}))
    setups.append(("3stage-one-at-a-time", 3, {"microbatches": 1, "max_batch_requests": 1}))
    for name, n, sched in setups:
        conf = derive(base, f"e4-{name}", stages=n, scheduler=sched,
                      recovery={"strategy": "A"})
        with Session(conf, f"e4-{name}", restart=False) as s:
            run_load(s.cluster.address, prompts[:4], args.max_new)        # warm-up
            # One request at a time is slow and has no batching noise: one repeat.
            for rep in range(1 if "one-at-a-time" in name else args.repeats):
                summary, _ = run_load(s.cluster.address, prompts, args.max_new)
                out.add({"setup": name, "stages": n, **{k: sched.get(k, "") for k in
                         ("microbatches", "batching", "max_batch_requests")},
                         "load": "closed", "rate": "", "rep": rep, **summary})
                print(f"e4 {name} closed #{rep}: {summary['throughput_tok_s']} tok/s, TTFT p50 "
                      f"{summary['ttft_ms_p50']} ms, latency p99 {summary['latency_s_p99']} s",
                      flush=True)
            if name in args.open_loop:
                for rate in args.rates:
                    summary, _ = run_open_loop(s.cluster.address, prompts, args.max_new, rate,
                                               seed=int(rate * 100))
                    out.add({"setup": name, "stages": n, **{k: sched.get(k, "") for k in
                             ("microbatches", "batching", "max_batch_requests")},
                             "load": "open", "rate": rate, "rep": 0,
                             **{k: v for k, v in summary.items() if k != "offered_rate"}})
                    print(f"e4 {name} open {rate}/s: {summary['throughput_tok_s']} tok/s, TTFT "
                          f"p50 {summary['ttft_ms_p50']} p99 {summary['ttft_ms_p99']} ms",
                          flush=True)


# ---------------------------------------------------------------------- E5

def measure(s: Session, prompts: list[dict], golden: dict, max_new: int) -> dict:
    """All prompts at once after a short warm-up: throughput, time per token, bytes
    between stages and to the standby, per-stage compute time, match against golden."""
    run_streams([Stream(s.stub, r, 8) for r in prompts[:4]])   # warm-up
    before = s.worker_stats()
    start = time.perf_counter()
    streams = run_streams([Stream(s.stub, r, max_new) for r in prompts])
    took = time.perf_counter() - start
    after = s.worker_stats()

    def delta(key, workers=None):
        return sum(after[w].get(key, 0) - before.get(w, {}).get(key, 0)
                   for w in after if workers is None or w in workers)

    stages = [w.id for w in s.config.stages]
    tokens = sum(len(st.tokens) for st in streams)
    exact = sum(st.tokens == golden[st.row["id"]] for st in streams)
    matched = sum(sum(a == b for a, b in zip(golden[st.row["id"]], st.tokens))
                  for st in streams)
    expected = sum(len(golden[st.row["id"]]) for st in streams)
    per_token = [(st.result.latency_s - st.result.ttft_s) * 1000 / (len(st.tokens) - 1)
                 for st in streams if st.result and len(st.tokens) > 1]
    stage_ms = {}
    for w in stages:
        batches = delta("batches", [w])
        stage_ms[w] = round(delta("compute_s", [w]) / batches * 1000, 3) if batches else 0.0
    return {"requests": len(prompts), "tokens": tokens, "seconds": round(took, 3),
            "throughput_tok_s": round(tokens / took, 2),
            "ms_per_token": round(statistics.fmean(per_token), 2),
            "activation_bytes": int(delta("bytes_sent", stages)),
            "bytes_per_token": round(delta("bytes_sent", stages) / tokens, 1),
            "checkpoint_bytes": int(delta("checkpoint_bytes", stages)),
            "checkpoint_mb_s": round(delta("checkpoint_bytes", stages) / took / 2**20, 2),
            "exact_requests": exact, "token_match_rate": round(matched / expected, 5),
            "client_errors": sum(bool(st.error) for st in streams),
            "stage_ms": stage_ms}


def e5(args) -> None:
    out = Csv("e5", args.out)
    base = Path(args.config)
    rows, golden, max_new = load_golden(golden_path(cfg.load(base), args.golden))
    prompts = [rows[i % len(rows)] for i in range(args.requests)]
    for wire in ("float32", "float16"):
        for strategy, k in [("A", None)] + [("C", k) for k in args.intervals]:
            if wire == "float16" and strategy != "A":
                continue          # checkpoint bandwidth doesn't depend on the wire format
            name = f"e5-{wire}-{strategy}{k or ''}"
            conf = derive(base, name, model={"wire_dtype": wire},
                          recovery={"strategy": strategy, **({"checkpoint_interval": k}
                                                              if k else {})})
            with Session(conf, name, restart=False) as s:
                m = measure(s, prompts, golden, max_new)
            m.pop("stage_ms")
            m.pop("client_errors")
            out.add({"wire": wire, "strategy": strategy, "k": k or "", **m})
            print(f"e5 {name}: {m['throughput_tok_s']} tok/s, "
                  f"{m['bytes_per_token'] / 1024:.1f} KB/token between stages, checkpoints "
                  f"{m['checkpoint_mb_s']} MB/s, {m['exact_requests']}/{len(prompts)} exact",
                  flush=True)


# ---------------------------------------------------------------------- two machines

def connect(args) -> Peer:
    if not args.peer_dir:
        raise SystemExit(f"{args.exp} needs a tail machine: --peer-dir (see slurm/twonode.sh)")
    print(f"waiting for the tail agent in {args.peer_dir}", flush=True)
    peer = Peer(args.peer_dir, wait_s=args.peer_wait_s)
    if args.peer_host:          # testing on one machine: the "other" host is 127.0.0.2
        peer.host = args.peer_host
    elif peer.host in local_names():
        raise SystemExit(f"the tail agent runs on this machine ({peer.host}); "
                         "two-node experiments need two nodes")
    print(f"tail {peer.host}: {', '.join(peer.gpus) or 'no GPUs'}", flush=True)
    return peer


def model_spec(base: Path) -> ModelSpec:
    model = cfg.load(base).model
    return ModelSpec.from_dir(resolve_model_dir(model.name, model.revision, weights=False))


NETCHECKS = itertools.count()


def netcheck(peer: Peer) -> dict:
    """TCP round trip and bulk throughput to the other node, and the same on this node
    (an agent in this process, reached through this machine's hostname)."""
    here = Path(f"logs/experiments/{STAMP}/loopback-{next(NETCHECKS)}")   # fresh each time
    agent = Agent(here)
    threading.Thread(target=agent.serve, args=(60,), daemon=True).start()
    local = Peer(here, wait_s=30)
    try:
        same = local.netcheck()
    finally:
        local.close()
    other = peer.netcheck()
    return {"same_" + k: v for k, v in same.items()} | {"other_" + k: v for k, v in other.items()}


# ---------------------------------------------------------------------- E5n

def e5n(args) -> None:
    """Head: 3 GPUs, tail: 1 GPU (both RTX 2080 Ti). Every setup keeps stage0 on GPU 0
    here and moves one process between this node and the other one."""
    peer = connect(args)
    try:
        e5n_run(args, peer)
    finally:
        peer.close()


def e5n_run(args, peer: Peer) -> None:
    out, kills, nets = Csv("e5n", args.out), Csv("e5n_kill", args.out), Csv("e5n_net", args.out)
    base = Path(args.config)
    rows, golden, max_new = load_golden(golden_path(cfg.load(base), args.golden))
    prompts = [rows[i % len(rows)] for i in range(args.requests)]
    spec = model_spec(base)
    half = spec.num_layers // 2
    there = peer.host
    places = {"same": (HOST, 1), "other": (there, 0)}

    def stages(where):
        host, gpu = places[where]
        return [("stage0", "stage", HOST, 0, (0, half)), ("stage1", "stage", host, gpu,
                                                         (half, spec.num_layers))]

    def with_standby(where):
        host, gpu = (HOST, 2) if where == "same" else (there, 0)
        return stages("same") + [("standby", "standby", host, gpu, None)]

    setups = []           # (name, moved, where, wire, strategy, k, workers)
    for wire in ("float32", "float16"):
        for where in ("same", "other"):
            setups.append((f"A-{wire}-{where}", "stage1", where, wire, "A", None,
                           stages(where)))
    for k in args.intervals:
        for where in ("same", "other"):
            setups.append((f"C{k}-{where}", "standby", where, "float32", "C", k,
                           with_standby(where)))

    for rep in range(args.repeats):
        try:            # a measurement of its own: never let it stop the runs
            net = netcheck(peer)
            nets.add({"rep": rep, "peer": there, **net})
            print(f"e5n net #{rep}: {net}", flush=True)
        except (OSError, EOFError, TimeoutError, RuntimeError) as e:
            print(f"e5n net #{rep}: failed ({type(e).__name__}: {e})", flush=True)
        for name, moved, where, wire, strategy, k, workers in setups:
            conf = layout(base, f"e5n-{name}", workers, model={"wire_dtype": wire},
                          recovery={"strategy": strategy,
                                    **({"checkpoint_interval": k} if k else {})})
            with Session(conf, f"e5n-{name}-{rep}", restart=False, peer=peer) as s:
                m = measure(s, prompts, golden, max_new)
            stage_ms = m.pop("stage_ms")
            out.add({"setup": name, "moved": moved, "where": where, "peer": there,
                     "wire": wire, "strategy": strategy, "k": k or "", "rep": rep, **m,
                     "stage0_ms": stage_ms.get("stage0", ""),
                     "stage1_ms": stage_ms.get("stage1", "")})
            print(f"e5n {name} #{rep}: {m['throughput_tok_s']} tok/s, {m['ms_per_token']} "
                  f"ms/token, {m['bytes_per_token'] / 1024:.1f} KB/token, checkpoints "
                  f"{m['checkpoint_mb_s']} MB/s, {m['exact_requests']}/{len(prompts)} exact",
                  flush=True)

    # kill -9 of whichever worker serves the last stage, with the replacement on the other
    # node. C: the standby there is promoted (its KV came over the network) and the
    # restarted victim becomes the next standby, so the next kill goes back the other
    # way. A: the stage on the other node is killed, and the coordinator notices through
    # its lease over the network and waits for it to restart there.
    trials = [("C4-other", "C", 4, with_standby("other")),
              ("A-other", "A", None, stages("other"))]
    batch_rows = [rows[i % len(rows)] for i in range(args.kill_batch)]
    for name, strategy, k, workers in trials:
        conf = layout(base, f"e5n-kill-{name}", workers,
                      recovery={"strategy": strategy, **({"checkpoint_interval": k} if k else {})})
        hosts = {w[0]: w[2] for w in workers}
        with Session(conf, f"e5n-kill-{name}", restart=True, peer=peer) as s:
            for trial in range(args.trials):
                s.settle()
                victim = list(s.status().pipeline)[-1]
                s.doom(victim)
                before = len(s.status().recoveries)
                at = args.kill_batch * (8 + 4 * trial)
                trigger = kill_at(s, victim, at)
                streams = run_streams([Stream(s.stub, r, max_new, trigger) for r in batch_rows])
                rec = s.recovery_after(before) if trigger.fired else None
                if not trigger.fired:
                    s.dead.discard((victim, incarnation(s.status(), victim)))
                exp = [golden[r["id"]] for r in batch_rows]
                got = [st.tokens for st in streams]
                r = {"setup": name, "victim": victim, "victim_host": hosts[victim],
                     "strategy": strategy, "k": k or "", "trial": trial,
                     "kill_after_tokens": at, "killed": bool(trigger.fired),
                     "requests": len(batch_rows),
                     "exact_requests": sum(e == g for e, g in zip(exp, got)),
                     "client_errors": sum(bool(st.error) for st in streams),
                     "client_max_gap_s": max(st.max_gap_s for st in streams),
                     **recovery_cols(rec)}
                kills.add(r)
                print(f"e5n kill {name} #{trial}: {victim} after {at} tokens: "
                      f"{r['exact_requests']}/{len(batch_rows)} exact, stall "
                      f"{r['client_max_gap_s']}s, replaced {r['replaced']}", flush=True)


# ---------------------------------------------------------------------- E6

def e6(args) -> None:
    """Head and tail: 2 GPUs each, of different types. Four stages: two here, two there."""
    peer = connect(args)
    try:
        e6_run(args, peer)
    finally:
        peer.close()


def e6_run(args, peer: Peer) -> None:
    import math

    out = Csv("e6", args.out)
    base = Path(args.config)
    rows, golden, max_new = load_golden(golden_path(cfg.load(base), args.golden))
    prompts = [rows[i % len(rows)] for i in range(args.requests)]
    n = model_spec(base).num_layers
    tail_gpus = peer.gpus or ["cpu", "cpu"]
    gpus = [(HOST, 0, GPU), (HOST, 1, GPU), (peer.host, 0, tail_gpus[0]),
            (peer.host, 1, tail_gpus[-1])]
    stages = len(gpus)

    # Profile both machines with micro-batches shaped like this workload.
    batch = math.ceil(len(prompts) / stages)
    prompt = round(statistics.fmean(len(r["prompt_token_ids"]) for r in prompts))
    shape = ["--batch", str(batch), "--prompt", str(prompt),
             "--context", str(prompt + max_new // 2)]
    pdir = Path(args.out) / "e6"
    pdir.mkdir(parents=True, exist_ok=True)
    head_out = pdir / f"profile_{HOST}_{STAMP}.json"
    run = subprocess.run([sys.executable, str(Path(__file__).with_name("profile_layers.py")),
                          "--config", str(base), "--out", str(head_out), *shape],
                         capture_output=True, text=True)
    if run.returncode != 0:
        raise SystemExit(f"profiling here failed:\n{run.stderr[-3000:]}")
    profiles = {HOST: json.loads(head_out.read_text()),
                peer.host: peer.profile(pdir / f"profile_{peer.host}_{STAMP}.json", shape)}
    for host, prof in profiles.items():
        print(f"e6 profile {host} ({prof['gpu']}): decode {prof['decode']}, "
              f"prefill {prof['prefill']}", flush=True)

    # Each group prefills once and then decodes up to max_new - 1 steps.
    costs = [placement.StageCost.from_profile(profiles[h], decode_weight=max_new - 1,
                                              prefill_weight=1) for h, _, _ in gpus]
    splits = {"equal": placement.equal_split(n, stages)}
    try:
        splits["spec"] = placement.spec_split([g for _, _, g in gpus], n)
    except KeyError as e:
        print(f"e6: no spec-sheet split ({e})", flush=True)
    splits["profiled"] = placement.best_split(costs, n)
    for name, cuts in list(splits.items()):
        same = next((m for m, c in splits.items() if c == cuts and m != name), None)
        if same and list(splits).index(same) < list(splits).index(name):
            print(f"e6 split {name}: {cuts}, same as {same}; not run again", flush=True)
            del splits[name]
            continue
        pred = placement.predict(costs, cuts)
        print(f"e6 split {name}: {cuts}, predicted ms {[round(t, 2) for t in pred]}",
              flush=True)

    hosts = [h for h, _, _ in gpus]
    calibrated: list | None = None

    def run(name: str, cuts: list[int], rep) -> list[float]:
        workers = [(f"stage{i}", "stage", host, gpu, (cuts[i], cuts[i + 1]))
                   for i, (host, gpu, _) in enumerate(gpus)]
        conf = layout(base, f"e6-{name}", workers, recovery={"strategy": "A"})
        with Session(conf, f"e6-{name}-{rep}", restart=False, peer=peer) as s:
            m = measure(s, prompts, golden, max_new)
        stage_ms = m.pop("stage_ms")
        measured = [stage_ms.get(f"stage{i}", 0.0) for i in range(stages)]
        pred = placement.predict(costs, cuts)
        cal = placement.predict(calibrated, cuts) if calibrated else [None] * stages
        if rep != "calibration":
            out.add({"split": name, "cuts": " ".join(map(str, cuts)), "rep": rep,
                     "gpus": " | ".join(f"{h}:{g}" for h, _, g in gpus), **m,
                     "slowest_stage_ms": max(measured),
                     "slowest_predicted_ms": round(max(pred), 3),
                     "slowest_calibrated_ms": round(max(cal), 3),
                     **{f"stage{i}_ms": measured[i] for i in range(stages)},
                     **{f"stage{i}_predicted_ms": round(pred[i], 3) for i in range(stages)},
                     **{f"stage{i}_calibrated_ms": round(cal[i], 3) for i in range(stages)}})
        print(f"e6 {name} {cuts} #{rep}: {m['throughput_tok_s']} tok/s, stage ms "
              f"{measured} (profile {[round(t, 1) for t in pred]}), "
              f"{m['exact_requests']}/{len(prompts)} exact, match "
              f"{m['token_match_rate']}", flush=True)
        return measured

    # Calibrate on the running pipeline: one run of the equal split, then each machine's
    # profile is rescaled by its measured/predicted ratio (relaylm/placement.calibrate).
    measured = run("equal", splits["equal"], "calibration")
    calibrated, factors = placement.calibrate(costs, hosts, splits["equal"], measured)
    cuts = placement.best_split(calibrated, n)
    same = next((m for m, c in splits.items() if c == cuts), None)
    print(f"e6 calibration: measured/profile per machine {factors}; calibrated split "
          f"{cuts}" + (f" (same as {same})" if same else ""), flush=True)
    (pdir / f"calibration_{STAMP}.json").write_text(json.dumps({
        "run": STAMP, "factors": factors, "equal_measured_ms": measured,
        "equal_predicted_ms": placement.predict(costs, splits["equal"]),
        "calibrated_split": cuts, "same_as": same}, indent=1) + "\n")
    if not same:
        splits["calibrated"] = cuts

    for rep in range(args.repeats):
        for name, cuts in splits.items():
            run(name, cuts, rep)


# ---------------------------------------------------------------------- main

def ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


def floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exp", choices=["e1", "e2", "e3", "e4", "e5", "e5n", "e6"])
    parser.add_argument("--config", default="configs/qwen1.5b.toml")
    parser.add_argument("--golden", default=None)
    parser.add_argument("--out", default="results/experiments")
    # E1
    parser.add_argument("--strategies", default="ABC")
    parser.add_argument("--k", type=int, default=None, help="checkpoint interval (B, C)")
    parser.add_argument("--batches", type=ints, default=[1, 32])
    parser.add_argument("--seeds", type=ints, default=[1, 2, 3])
    parser.add_argument("--trials", type=int, default=2, help="per seed and batch size")
    # E2
    parser.add_argument("--configs", default="A,B4,C4,C1,C16",
                        type=lambda t: [x for x in t.split(",") if x])
    parser.add_argument("--contexts", type=ints, default=[256, 1024, 4096])
    parser.add_argument("--fail-at", type=ints, default=[16, 48, 112])
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--reps", type=int, default=1,
                        help="E2: steady run plus fault trials, this many times per context")
    parser.add_argument("--rep-start", type=int, default=0,
                        help="E2: first repetition number (picks the fault seeds)")
    # E3
    parser.add_argument("--pauses", type=floats, default=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--drops", type=floats, default=[0.0, 0.01, 0.05, 0.1])
    parser.add_argument("--delays", type=floats, default=[0.0, 5.0, 20.0])
    parser.add_argument("--heartbeat-drops", type=floats, default=[0.2, 0.5, 0.7])
    parser.add_argument("--heartbeat-seconds", type=float, default=60.0)
    parser.add_argument("--heartbeat-ready-s", type=float, default=300.0,
                        help="give up on a heartbeat-loss level if the cluster is not up by then")
    # E4
    parser.add_argument("--stages", type=ints, default=[1, 2, 3])
    parser.add_argument("--microbatches", type=ints, default=[1, 2, 3, 4, 6])
    parser.add_argument("--rates", type=floats, default=[0.5, 1, 2, 4, 8])
    parser.add_argument("--open-loop", default="3stage-mb3,1stage-mb1,3stage-static",
                        type=lambda t: [x for x in t.split(",") if x])
    # E5, E5n
    parser.add_argument("--intervals", type=ints, default=[1, 4, 16])
    parser.add_argument("--kill-batch", type=int, default=8,
                        help="E5n: requests in flight during the kill trials")
    # Two machines (E5n, E6)
    parser.add_argument("--peer-dir", default=None,
                        help="directory where the tail agent announces itself")
    parser.add_argument("--peer-wait-s", type=float, default=1800)
    parser.add_argument("--peer-host", default=None,
                        help="use this name for the tail's host (tests on one machine)")
    args = parser.parse_args()

    if args.exp == "e4" and args.requests == 4:
        args.requests = 48
    if args.exp in ("e5", "e5n") and args.requests == 4:
        args.requests = 32
    if args.exp == "e6" and args.requests == 4:
        args.requests = 48
    if args.exp == "e3" and args.max_new == 128:
        args.max_new = 64
    if args.exp == "e4" and args.max_new == 128:
        args.max_new = 64
    print(f"{args.exp} on {HOST} ({GPU}), config {args.config}, run {STAMP}", flush=True)
    {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e5n": e5n, "e6": e6}[args.exp](args)
    return 0


if __name__ == "__main__":
    code = main()
    # Exit at once: results are written, the clusters stopped. A gRPC thread left behind
    # once kept a finished run alive until its time limit (holding the GPU node).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
