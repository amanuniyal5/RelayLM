"""Plots and summary tables for the Phase 4 experiments, made from the CSV files only.

    python scripts/plots.py [--results results/experiments] [--out results/plots]

Writes one PNG per figure and summary.md (the numbers behind every figure, as tables).
Colors: strategies A, B, C take the first three slots of the reference categorical
palette (blue, orange, aqua), which stay distinguishable for color-blind readers; every
bar carries its value as text, so no reading depends on color alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]     # categorical slots 1-4
STRATEGY_COLOR = {"A": SERIES[0], "B": SERIES[1], "C": SERIES[2]}
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]       # sequential blue, ordinal steps

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK_2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 6,
})


SETUP_COLORS = {"3stage-mb3": "#6250d6", "1stage-mb1": "#52514e", "3stage-static": "#8a8984"}
SETUP_NAMES = {"1stage-mb1": "1-stage RelayLM (one GPU)","3stage-mb3": "3 stages, continuous batching",
               "3stage-static": "3 stages, static batching"}


def read(results: Path, exp: str) -> list[dict]:
    rows = []
    for path in sorted((results / exp).glob("*.csv")):
        with open(path) as f:
            rows += list(csv.DictReader(f))
    return rows


def num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def bar_labels(ax, bars, fmt="{:.2f}"):
    for b in bars:
        h = b.get_height()
        if h == h:   # not NaN
            down = h < 0          # below a bar that hangs under zero
            ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                        xytext=(0, -3 if down else 3), textcoords="offset points",
                        ha="center", va="top" if down else "bottom", fontsize=8,
                        color=INK_2)


def save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=180)
    plt.close(fig)
    print(f"wrote {out / name}.png")


def table(title: str, header: list[str], rows: list[list]) -> str:
    def cell(v):
        if v is None:
            return ""
        if isinstance(v, float):
            return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"
        return str(v)
    lines = [f"### {title}", "", "| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(lines) + "\n\n"


# ---------------------------------------------------------------------- E1

def detection(r) -> float:
    """The part of the client's stall before the recovery started waiting: the stall minus
    restart wait, reconfiguration and replay. (detect_s is the lease age of the reason
    that started a recovery; when a refused send noticed the failure at once, older
    records give a later lease expiry's age there instead.)"""
    return max(0.0, num(r["client_max_gap_s"]) - num(r["wait_s"], 0)
               - num(r["reconfigure_s"], 0) - num(r["catch_up_s"], 0))


def after_detection(r) -> float:
    """What a recovery cost once the failure was known: waiting for a replacement,
    reconfiguring and replaying. Unlike the client's stall, it doesn't depend on whether
    the killed process was the first stage (noticed at once) or not (lease)."""
    return num(r["wait_s"], 0) + num(r["reconfigure_s"], 0) + num(r["catch_up_s"], 0)


def e1(rows, out) -> str:
    if not rows:
        return ""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["strategy"], int(r["batch"]))].append(r)
    strategies = sorted({s for s, _ in groups})
    batches = sorted({b for _, b in groups})

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    width = 0.8 / len(strategies)
    for i, s in enumerate(strategies):
        xs = [j + (i - (len(strategies) - 1) / 2) * width for j in range(len(batches))]
        stall = [med(num(r["client_max_gap_s"]) for r in groups[(s, b)]) for b in batches]
        replay = [med(num(r["replayed_tokens"]) for r in groups[(s, b)]) for b in batches]
        bar_labels(axes[0], axes[0].bar(xs, stall, width * 0.9, color=STRATEGY_COLOR[s],
                                        label=f"Strategy {s}"))
        bar_labels(axes[1], axes[1].bar(xs, replay, width * 0.9, color=STRATEGY_COLOR[s]),
                   "{:.0f}")
    for ax, title, ylabel in [(axes[0], "Client stall after kill -9 (median)", "seconds"),
                              (axes[1], "Tokens recomputed per recovery (median)", "tokens")]:
        ax.set_xticks(range(len(batches)), [f"batch {b}" for b in batches])
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left")
    save(fig, out, "e1_recovery")

    body = []
    for (s, b), rs in sorted(groups.items()):
        exact = sum(int(r["exact_requests"]) for r in rs)
        total = sum(int(r["requests"]) for r in rs)
        body.append([s, b, len(rs), f"{exact}/{total}",
                     min(num(r["token_match_rate"], 1) for r in rs),
                     max(int(r["first_divergence"] or 0) for r in rs),
                     med(num(r["client_max_gap_s"]) for r in rs),
                     med(detection(r) for r in rs),
                     med(num(r["wait_s"]) for r in rs),
                     med(num(r["catch_up_s"]) for r in rs),
                     med(num(r["kept_tokens"]) for r in rs),
                     med(num(r["replayed_tokens"]) for r in rs),
                     sum(int(num(r["replay_mismatches"], 0)) for r in rs)])
    return table("E1: recovery preserves output", [
        "strategy", "batch", "trials", "exact requests", "worst token match",
        "first divergent step (worst)", "stall s (median)", "detection s", "restart wait s",
        "replay s",
        "KV kept", "tokens replayed", "replay mismatches"], body)


# ---------------------------------------------------------------------- E2

def e2(rows, out) -> str:
    if not rows:
        return ""
    scheduled = [r for r in rows if r["kind"] == "fault"]
    faults = [r for r in scheduled if r["recovered"] == "True"]
    steady = [r for r in rows if r["kind"] == "steady"]
    contexts = sorted({int(r["context"]) for r in rows})
    configs = sorted({r["config"] for r in rows}, key=lambda c: (c[0], int(c[1:] or 0)))
    main = [c for c in configs if c in ("A", "B4", "C4")] or configs[:3]

    fig, axes = plt.subplots(1, len(contexts), figsize=(3.4 * len(contexts), 3.4),
                             sharey=True, squeeze=False)
    for ax, ctx in zip(axes[0], contexts):
        for c in main:
            pts = defaultdict(list)
            for r in faults:
                if r["config"] == c and int(r["context"]) == ctx:
                    pts[int(r["fail_at"])].append(after_detection(r))
            xs = sorted(pts)
            ax.plot(xs, [med(pts[x]) for x in xs], marker="o", color=STRATEGY_COLOR[c[0]],
                    label=c if c == "A" else f"{c[0]}, k={c[1:]}")
        ax.set_title(f"{ctx}-token prompts", loc="left")
        ax.set_xlabel("tokens generated before the kill")
        ax.set_xticks(sorted({int(r["fail_at"]) for r in faults}))
    top = max((after_detection(r) for r in faults if r["config"] in main), default=1.0)
    axes[0][0].set_ylim(0, top * 1.08)      # shared by every panel
    axes[0][0].set_ylabel("recovery after detection (s)")
    axes[0][0].legend(loc="best", fontsize=8)
    save(fig, out, "e2_stall")

    # Steady-state cost of checkpointing: throughput relative to strategy A.
    base = {int(r["context"]): med(num(x["throughput_tok_s"]) for x in steady
                                   if x["config"] == "A" and x["context"] == r["context"])
            for r in steady}
    others = [c for c in configs if c != "A"]
    if others and any(base.values()):
        fig, ax = plt.subplots(figsize=(7, 3.4))
        width = 0.8 / len(others)
        palette = {c: STRATEGY_COLOR[c[0]] for c in others}
        for i, c in enumerate(others):
            xs = [j + (i - (len(others) - 1) / 2) * width for j in range(len(contexts))]
            ys = []
            for ctx in contexts:
                t = med(num(r["throughput_tok_s"]) for r in steady
                        if r["config"] == c and int(r["context"]) == ctx)
                ys.append(100 * (t / base[ctx] - 1) if t and base.get(ctx) else float("nan"))
            # C's intervals as shades of one hue, darkest = most frequent checkpoints.
            shade = {"1": 1.0, "4": 0.7, "16": 0.4}.get(c[1:], 1.0) if c[0] == "C" else 1.0
            bars = ax.bar(xs, ys, width * 0.9, color=palette[c], alpha=shade,
                          label=f"{c[0]}, k={c[1:]}")
            bar_labels(ax, bars, "{:+.1f}%")
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xticks(range(len(contexts)), [f"{c} tokens" for c in contexts])
        ax.set_ylabel("throughput vs strategy A (%)")
        # Widest run-to-run range of any one setup, as a share of its median.
        spread = max((max(t) - min(t)) / med(t) * 100
                     for c in configs for ctx in contexts
                     for t in [[num(r["throughput_tok_s"]) for r in steady
                                if r["config"] == c and int(r["context"]) == ctx]] if t)
        ax.set_title(f"Steady-state cost of checkpointing\n(median of 3 runs; one setup's "
                     f"runs span up to {spread:.0f}% of its median)", loc="left")
        ax.grid(axis="x", visible=False)
        ax.legend(ncol=len(others), loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
        ax.margins(y=0.12)
        save(fig, out, "e2_overhead")

    body = []
    for c in configs:
        for ctx in contexts:
            st = [r for r in steady if r["config"] == c and int(r["context"]) == ctx]
            for fa in sorted({int(r["fail_at"]) for r in faults}):
                fs = [r for r in faults if r["config"] == c and int(r["context"]) == ctx
                      and int(r["fail_at"]) == fa]
                if not fs:
                    continue
                body.append([c, ctx, fa, len(fs), med(num(r["client_max_gap_s"]) for r in fs),
                             med(after_detection(r) for r in fs),
                             med(num(r["wait_s"]) for r in fs),
                             med(num(r["reconfigure_s"]) for r in fs),
                             med(num(r["catch_up_s"]) for r in fs),
                             med(num(r["kept_tokens"]) for r in fs),
                             med(num(r["replayed_tokens"]) for r in fs),
                             med(num(r["throughput_tok_s"]) for r in st),
                             med(num(r["checkpoint_mb"]) for r in st),
                             f"{sum(int(r['exact_requests']) for r in fs)}/"
                             f"{sum(int(r['requests']) for r in fs)}"])
    text = table("E2: checkpoint crossover", [
        "config", "prompt tokens", "killed after", "trials", "stall s",
        "after detection s", "restart wait s", "reconfigure s", "replay s",
        "KV kept", "tokens replayed", "steady tok/s", "checkpoint MB", "same as no failure"],
        body)
    # Rows from the first run (Nov 8) have no "rep" column; the re-run added --reps.
    first = [r for r in faults if "rep" not in r]
    missed = [r for r in scheduled if r["recovered"] != "True"]
    note = (f"Trials counts kills that fired and led to a recovery: {len(faults)} of the "
            f"{len(scheduled)} scheduled, {sum(int(r['requests']) for r in faults)} responses. ")
    if missed:
        cells = "; ".join(sorted({f"{r['config']} at {r['context']} tokens, step {r['fail_at']}"
                                  for r in missed}))
        note += (f"In the other {len(missed)} ({cells}) the kill never fired: the first run "
                 "killed only when the first request reached that step, and it had already "
                 "finished. ")
    if first and len(first) < len(faults):
        note += (f"{len(first)} of the {len(faults)} trials come from that first run, recorded "
                 "before the kill-trigger fix; the rest from the re-run.")
    return text + note.rstrip() + "\n\n"


# ---------------------------------------------------------------------- E3

def e3(rows, out) -> str:
    if not rows:
        return ""
    text = ""
    pauses = [r for r in rows if r["test"] == "pause"]
    if pauses:
        lease = num(pauses[0]["lease_s"]) + num(pauses[0]["margin_s"])
        by = defaultdict(list)
        for r in pauses:
            by[num(r["pause_s"])].append(r)
        xs = sorted(by)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        frac = [sum(r["recovered"] == "True" for r in by[x]) / len(by[x]) for x in xs]
        axes[0].plot(xs, frac, marker="o", color=SERIES[0])
        axes[0].set_ylabel("trials with a recovery")
        axes[0].set_ylim(-0.05, 1.05)
        det = [(x, med(num(r["detect_s"]) for r in by[x])) for x in xs]
        det = [(x, d) for x, d in det if d is not None]
        axes[1].plot([x for x, _ in det], [d for _, d in det], marker="o", color=SERIES[0])
        axes[1].set_ylabel("time to declare failure (s)")
        axes[1].set_ylim(bottom=0)
        axes[1].set_xlim(axes[0].get_xlim())
        for ax, title in [(axes[0], "Pause length vs failure declared"),
                          (axes[1], "Detection time when declared")]:
            ax.axvline(lease, color=INK_2, linestyle="--", linewidth=1)
            ax.annotate("lease + margin", (lease, ax.get_ylim()[1]), xytext=(4, -12),
                        textcoords="offset points", fontsize=8, color=INK_2)
            ax.set_xlabel("pause (s)")
            ax.set_title(title, loc="left")
        save(fig, out, "e3_pause")
        text += table("E3a: pauses (SIGSTOP/SIGCONT)", [
            "pause s", "trials", "recovered", "detect s (median)", "exact", "client errors",
            "stale results refused"],
            [[x, len(by[x]), sum(r["recovered"] == "True" for r in by[x]),
              med(num(r["detect_s"]) for r in by[x]),
              f"{sum(int(r['exact_requests']) for r in by[x])}/{len(by[x])}",
              sum(int(r["client_errors"]) for r in by[x]),
              sum(int(num(r["stale_rejected"], 0)) for r in by[x])] for x in xs])
    drops = [r for r in rows if r["test"] == "drop"]
    if drops:
        delays = sorted({num(r["delay_ms"]) for r in drops})
        fig, ax = plt.subplots(figsize=(6, 3.4))
        for i, d in enumerate(delays):
            pts = sorted((num(r["drop"]), num(r["throughput_tok_s"])) for r in drops
                         if num(r["delay_ms"]) == d)
            ax.plot([100 * p for p, _ in pts], [t for _, t in pts], marker="o",
                    color=RAMP[min(i, len(RAMP) - 1)], label=f"{d:.0f} ms delay")
        ax.set_xlabel("messages dropped (%)")
        ax.set_ylabel("throughput (tokens/s)")
        ax.set_title("Lost and delayed messages: throughput", loc="left")
        ax.legend()
        save(fig, out, "e3_drop")
        text += table("E3b: delay/drop proxy on Forward and ReportTokens (one run per level)", [
            "drop", "delay ms", "exact", "client errors", "batches resent",
            "repeated results refused", "stages recomputed a repeat", "reconfigurations",
            "tok/s"],
            [[num(r["drop"]), num(r["delay_ms"]), f"{r['exact_requests']}/{r['requests']}",
              r["client_errors"], r["retries"], r["duplicates_rejected"], r["repeats"],
              "yes" if r["recovered"] == "True" else "no", num(r["throughput_tok_s"])]
             for r in sorted(drops, key=lambda r: (num(r["drop"]), num(r["delay_ms"])))])
    hb = [r for r in rows if r["test"] == "heartbeat-drop"]
    if hb:
        text += table("E3c: lost heartbeats (each declared worker exits and is restarted; one run per level)", [
            "heartbeats dropped", "false failure declarations", "of which recoveries",
            "exact", "client errors", "tok/s", "longest client gap s"],
            [[num(r["drop"]), r["false_failures"], r["recovered"],
              f"{r['exact_requests']}/{r['requests']}" if r["requests"] != "0"
              else "cluster never fully up", r["client_errors"], num(r["throughput_tok_s"]),
              num(r["client_max_gap_s"])] for r in sorted(hb, key=lambda r: num(r["drop"]))])
    return text


# ---------------------------------------------------------------------- E4

def e4(rows, out) -> str:
    if not rows:
        return ""
    closed = [r for r in rows if r["load"] == "closed"]
    opened = [r for r in rows if r["load"] == "open"]
    setups = list(dict.fromkeys(r["setup"] for r in closed))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    vals = [med(num(r["throughput_tok_s"]) for r in closed if r["setup"] == s) for s in setups]
    bars = ax.bar(range(len(setups)), vals, 0.6, color=SERIES[0])
    bar_labels(ax, bars, "{:.0f}")
    ax.set_xticks(range(len(setups)), [s.replace("stage-", " stage, ").replace("mb", "mb ")
                                       for s in setups], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("tokens/s")
    ax.set_title("Throughput, 48 requests at once (closed loop)", loc="left")
    ax.grid(axis="x", visible=False)
    save(fig, out, "e4_throughput")
    if opened:
        names = list(dict.fromkeys(r["setup"] for r in opened))
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for i, s in enumerate(names):
            pts = sorted((num(r["rate"]), num(r["ttft_ms_p50"]), num(r["latency_s_p99"]))
                         for r in opened if r["setup"] == s)
            # Setups, not strategies: greys for the references, one accent (violet, a hue
            # no strategy uses) for continuous batching across 3 stages.
            color = SETUP_COLORS.get(s, INK_2)
            axes[0].plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=color,
                         label=SETUP_NAMES.get(s, s))
            axes[1].plot([p[0] for p in pts], [p[2] for p in pts], marker="o", color=color)
        axes[0].set_ylabel("time to first token, p50 (ms)")
        axes[1].set_ylabel("request latency, p99 (s)")
        for ax in axes:
            ax.set_xlabel("offered load (requests/s)")
        axes[0].set_title("Open loop: first token", loc="left")
        axes[1].set_title("Open loop: tail latency", loc="left")
        axes[0].legend(fontsize=8)
        save(fig, out, "e4_latency")
    body = [[s, sum(r["setup"] == s for r in closed),
             med(num(r["throughput_tok_s"]) for r in closed if r["setup"] == s),
             med(num(r["ttft_ms_p50"]) for r in closed if r["setup"] == s),
             med(num(r["ttft_ms_p99"]) for r in closed if r["setup"] == s),
             med(num(r["latency_s_p50"]) for r in closed if r["setup"] == s),
             med(num(r["latency_s_p99"]) for r in closed if r["setup"] == s)]
            for s in setups]
    text = table("E4a: closed loop", ["setup", "runs", "tok/s", "TTFT p50 ms", "TTFT p99 ms",
                                      "latency p50 s", "latency p99 s"], body)
    text += ("`1stage-mb1` is the single-GPU baseline: RelayLM with one stage, still behind "
             "the coordinator and gRPC, not a bare model process.\n\n")
    if opened:
        text += table("E4b: open loop (one run per rate)", [
            "setup", "offered req/s", "tok/s", "TTFT p50 ms", "TTFT p99 ms", "latency p99 s"],
                      [[r["setup"], num(r["rate"]), num(r["throughput_tok_s"]),
                        num(r["ttft_ms_p50"]), num(r["ttft_ms_p99"]), num(r["latency_s_p99"])]
                       for r in opened])
    return text


# ---------------------------------------------------------------------- E5

def e5(rows, out) -> str:
    if not rows:
        return ""
    a = [r for r in rows if r["strategy"] == "A"]
    c = [r for r in rows if r["strategy"] == "C"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    wires = ["float32", "float16"]
    vals = [med(num(r["bytes_per_token"]) / 1024 for r in a if r["wire"] == w) for w in wires]
    bars = axes[0].bar(range(2), vals, 0.5, color=[SERIES[0], RAMP[0]])
    bar_labels(axes[0], bars, "{:.1f} KB")
    axes[0].set_xticks(range(2), ["fp32 activations", "fp16 activations"])
    axes[0].set_ylabel("KB per generated token")
    axes[0].set_title("Bytes between stages per token", loc="left")
    axes[0].grid(axis="x", visible=False)
    if c:
        ks = sorted({int(r["k"]) for r in c})
        vals = [med(num(r["checkpoint_bytes"]) / num(r["tokens"]) / 1024
                    for r in c if int(r["k"]) == k) for k in ks]
        bars = axes[1].bar(range(len(ks)), vals, 0.5, color=STRATEGY_COLOR["C"])
        bar_labels(axes[1], bars, "{:.0f} KB")
        axes[1].set_xticks(range(len(ks)), [f"k={k}" for k in ks])
        axes[1].set_ylabel("KB per generated token")
        axes[1].set_title("KV checkpoints to the standby (strategy C)", loc="left")
        axes[1].grid(axis="x", visible=False)
    save(fig, out, "e5_network")

    groups = {}
    for r in rows:
        groups.setdefault((r["wire"], r["strategy"], r["k"]), []).append(r)
    base = med(num(r["throughput_tok_s"]) for r in a if r["wire"] == "float32")
    body = []
    for (wire, strategy, k), rs in sorted(groups.items(), key=lambda g: (
            g[0][0] != "float32", g[0][1], int(g[0][2] or 0))):
        tput = med(num(r["throughput_tok_s"]) for r in rs)
        body.append([wire, strategy, k, len(rs), tput,
                     f"{(tput / base - 1) * 100:+.1f}%" if base else "",
                     med(num(r["ms_per_token"]) for r in rs),
                     med(num(r["bytes_per_token"]) for r in rs),
                     med(num(r["checkpoint_bytes"]) / num(r["tokens"]) / 1024 for r in rs),
                     f"{sum(int(r['exact_requests']) for r in rs)}/"
                     f"{sum(int(r['requests']) for r in rs)}"])
    return table("E5: network cost (one node; medians over runs)", [
        "wire", "strategy", "k", "runs", "tok/s", "vs fp32 A", "ms/token",
        "bytes/token between stages", "checkpoint KB/token", "exact"], body)


# ---------------------------------------------------------------------- E5n

SAME_COLOR, OTHER_COLOR = "#8a8984", SERIES[0]     # grey baseline, one accent


def e5n(rows, kills, nets, out) -> str:
    if not rows:
        return ""
    groups = []                  # (label, same rows, other rows)
    for wire, label in (("float32", "A, fp32"), ("float16", "A, fp16")):
        pick = [r for r in rows if r["strategy"] == "A" and r["wire"] == wire]
        groups.append((label, [r for r in pick if r["where"] == "same"],
                       [r for r in pick if r["where"] == "other"]))
    for k in sorted({int(r["k"]) for r in rows if r["strategy"] == "C"}):
        pick = [r for r in rows if r["strategy"] == "C" and int(r["k"]) == k]
        groups.append((f"C, k={k}", [r for r in pick if r["where"] == "same"],
                       [r for r in pick if r["where"] == "other"]))
    tput = lambda rs: med(num(r["throughput_tok_s"]) for r in rs)  # noqa: E731

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    xs = range(len(groups))
    w = 0.36
    same = ax.bar([x - w / 2 for x in xs], [tput(g[1]) for g in groups], w * 0.95,
                  color=SAME_COLOR, label="moved process on the same node")
    other = ax.bar([x + w / 2 for x in xs], [tput(g[2]) for g in groups], w * 0.95,
                   color=OTHER_COLOR, label="on the other node")
    bar_labels(ax, same, "{:.0f}")
    for b, g in zip(other, groups):
        a, o = tput(g[1]), tput(g[2])
        if a and o:
            ax.annotate(f"{o:.0f} ({(o / a - 1) * 100:+.0f}%)",
                        (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8,
                        color=INK_2)
    ax.set_xticks(list(xs), [g[0] for g in groups])
    ax.set_ylabel("tokens/s (32 requests)")
    ax.set_title("Moving stage 1 (A) or the standby (C) to another node "
                 "(median of runs)", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_ylim(0, max(tput(g[1]) or 0 for g in groups) * 1.22)
    save(fig, out, "e5n_two_nodes")

    body = []
    for label, s_rows, o_rows in groups:
        for where, rs in (("same node", s_rows), ("other node", o_rows)):
            if not rs:
                continue
            body.append([label, where, len(rs), tput(rs),
                         med(num(r["ms_per_token"]) for r in rs),
                         med(num(r["stage1_ms"]) for r in rs),
                         med(num(r["bytes_per_token"]) / 1024 for r in rs),
                         med(num(r["checkpoint_bytes"]) / num(r["tokens"]) / 1024 for r in rs),
                         f"{sum(int(r['exact_requests']) for r in rs)}/"
                         f"{sum(int(r['requests']) for r in rs)}"])
    text = table("E5n: two nodes, one process moved (medians over runs)", [
        "setup", "moved process", "runs", "tok/s", "ms/token", "stage1 ms/batch",
        "KB/token between stages", "checkpoint KB/token", "exact"], body)
    if nets:
        keys = ["rtt_ms_p50", "rtt_ms_p99", "throughput_mb_s"]
        text += table("E5n: TCP between processes (median of checks)",
                      ["path", "round trip p50 ms", "round trip p99 ms", "MB/s"],
                      [[f"{where} node", *[med(num(r[f"{where}_{k}"]) for r in nets)
                                           for k in keys]] for where in ("same", "other")])
    if kills:
        body = []
        for setup in dict.fromkeys(r["setup"] for r in kills):
            rs = [r for r in kills if r["setup"] == setup and r["killed"] == "True"]
            if not rs:
                continue
            gaps = [num(r["client_max_gap_s"]) for r in rs]
            victims = ", ".join(dict.fromkeys(f"{r['victim']} on {r['victim_host']}" for r in rs))
            body.append([setup, victims, len(rs),
                         f"{sum(int(r['exact_requests']) for r in rs)}/"
                         f"{sum(int(r['requests']) for r in rs)}",
                         med(gaps), max(gaps), med(num(r["detect_s"]) for r in rs),
                         med(num(r["replayed_tokens"]) for r in rs),
                         ", ".join(dict.fromkeys(r["replaced"] or f"{r['victim']} restarted"
                                                 for r in rs))])
        text += table("E5n: kill -9 with the replacement on the other node", [
            "setup", "victims", "trials", "exact", "stall p50 s",
            "stall max s", "detect s", "tokens replayed", "replaced by"], body)
    return text


# ---------------------------------------------------------------------- E6

SPLIT_COLOR = {"equal": "#8a8984", "spec": "#c9c8c4", "profiled": "#86b6ef",
               "calibrated": SERIES[0]}
SPLIT_NAME = {"equal": "equal split", "spec": "spec-sheet split",
              "profiled": "profiled split", "calibrated": "calibrated split"}


def e6(rows, profiles, calibrations, out) -> str:
    """One figure and table per run (pair of nodes); the profiles of each run's nodes."""
    if not rows:
        return ""
    text = ""
    for run in dict.fromkeys(r["run"] for r in rows):
        rs = [r for r in rows if r["run"] == run]
        gpus = [g.split(":", 1)[1].replace("NVIDIA GeForce ", "") for g in rs[0]["gpus"].split(" | ")]
        nodes = [g.split(":", 1)[0] for g in rs[0]["gpus"].split(" | ")]
        mixed = len(set(gpus)) > 1
        label = "mixed GPUs" if mixed else "same GPUs"
        where = ", ".join(f"{n} ({g})" for n, g in dict.fromkeys(zip(nodes, gpus)))
        text += e6_run(rs, out, f"e6_placement_{'mixed' if mixed else 'same'}",
                       f"E6, {label}: {where}",
                       [p for p in profiles if p.get("run") == run],
                       next((c for c in calibrations if c.get("run") == run), None))
    return text


def e6_run(rows, out, name, title, profiles, calibration) -> str:
    # Splits with the same layers are one placement (on identical GPUs the spec-sheet
    # split is the equal split): file them under the first name.
    order = ("equal", "spec", "profiled", "calibrated")
    first = {}
    for s in order:
        for r in rows:
            if r["split"] == s:
                first.setdefault(r["cuts"], s)
    splits = [s for s in order if s in first.values()]
    by = {s: [r for r in rows if first[r["cuts"]] == s] for s in splits}
    stages = sorted({k[:-3] for k in rows[0] if re.fullmatch(r"stage\d+_ms", k)})
    # The line is the model the best split came from: calibrated when the run has it.
    model = "calibrated" if rows[0].get("stage0_calibrated_ms") else "predicted"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
    tput = [med(num(r["throughput_tok_s"]) for r in by[s]) for s in splits]
    bars = axes[0].bar(range(len(splits)), tput, 0.55, color=[SPLIT_COLOR[s] for s in splits])
    for b, t in zip(bars, tput):         # the median inside the bar, clear of the run dots
        axes[0].annotate(f"median {t:.0f}", (b.get_x() + b.get_width() / 2, t / 2),
                         ha="center", va="center", fontsize=8, color=INK)
    for i, s in enumerate(splits):       # every run, so the spread shows beside the median
        runs = [num(r["throughput_tok_s"]) for r in by[s]]
        axes[0].scatter([i] * len(runs), runs, s=14, color=INK, zorder=3,
                        label="one run" if i == 0 else None)
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].set_xticks(range(len(splits)), [SPLIT_NAME[s].replace(" split", "")
                                            for s in splits])
    axes[0].set_ylabel("tokens/s (48 requests)")
    axes[0].set_title("Throughput", loc="left")
    axes[0].grid(axis="x", visible=False)
    axes[0].set_ylim(0, max(tput) * 1.18)

    w = 0.8 / len(splits)
    for i, s in enumerate(splits):
        meas = [med(num(r[f"{st}_ms"]) for r in by[s]) for st in stages]
        pred = [med(num(r[f"{st}_{model}_ms"]) for r in by[s]) for st in stages]
        xs = [j + (i - (len(splits) - 1) / 2) * w for j in range(len(stages))]
        axes[1].bar(xs, meas, w * 0.92, color=SPLIT_COLOR[s], label=SPLIT_NAME[s])
        axes[1].scatter(xs, pred, marker="_", s=180, color=INK, linewidths=1.6, zorder=3,
                        label=("calibrated model" if model == "calibrated" else "profile")
                        if i == 0 else None)
    placed = rows[0]["gpus"].split(" | ")
    axes[1].set_xticks(range(len(stages)),
                       [f"{st}\n{g.split(':', 1)[0]}" for st, g in zip(stages, placed)])
    axes[1].set_ylabel("ms per micro-batch")
    axes[1].set_title("Time per micro-batch by stage (bar: measured, line: model)",
                      loc="left")
    axes[1].grid(axis="x", visible=False)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    save(fig, out, name)

    base = med(num(r["throughput_tok_s"]) for r in by.get("equal", []))
    body = []
    for s in splits:
        rs = by[s]
        cut = [int(c) for c in rs[0]["cuts"].split()]
        t = med(num(r["throughput_tok_s"]) for r in rs)
        body.append([SPLIT_NAME[s], " / ".join(str(b - a) for a, b in zip(cut, cut[1:])),
                     len(rs), t, f"{(t / base - 1) * 100:+.1f}%" if base else "",
                     med(num(r["slowest_stage_ms"]) for r in rs),
                     med(num(r["slowest_predicted_ms"]) for r in rs),
                     med(num(r.get("slowest_calibrated_ms")) for r in rs),
                     f"{sum(int(r['exact_requests']) for r in rs)}/"
                     f"{sum(int(r['requests']) for r in rs)}",
                     med(num(r["token_match_rate"]) for r in rs)])
    text = table(f"{title} (medians over runs)", [
        "split", "layers per stage", "runs", "tok/s", "vs equal", "slowest stage ms",
        "slowest by profile ms", "slowest by calibrated model ms", "exact",
        "token match rate"], body)
    # With a few runs per split, a split differs from the equal split only if their run
    # ranges are apart; overlapping ranges mean the "vs equal" median is within noise.
    equal = [num(r["throughput_tok_s"]) for r in by.get("equal", [])]
    if equal and len(splits) > 1:
        lo, hi = min(equal), max(equal)
        apart = [SPLIT_NAME[s] for s in splits if s != "equal"
                 and (max(num(r["throughput_tok_s"]) for r in by[s]) < lo
                      or min(num(r["throughput_tok_s"]) for r in by[s]) > hi)]
        text += f"Run-to-run spread: the equal split's runs ran {lo:.0f}–{hi:.0f} tok/s. "
        text += (f"Runs apart from that range: {', '.join(apart)}.\n\n" if apart else
                 "Every other split's runs overlap that range, so no \"vs equal\" figure "
                 "above is beyond run-to-run noise.\n\n")
    if profiles:
        prow = []
        factors = (calibration or {}).get("factors", {})
        for p in profiles:
            d, pf = p["decode"], p["prefill"]
            prow.append([p["host"], p["gpu"].replace("NVIDIA GeForce ", ""), p["batch"],
                         d["fixed_ms"], d["per_layer_ms"], d["first_extra_ms"],
                         d["last_extra_ms"], pf["per_layer_ms"], factors.get(p["host"])])
        text += table(f"{title}: stage-time profile per node (ms per micro-batch)", [
            "node", "GPU", "requests per micro-batch", "decode fixed", "decode per layer",
            "embedding", "norm + output head", "prefill per layer",
            "measured / profile"], prow)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results/experiments")
    parser.add_argument("--out", default="results/plots")
    args = parser.parse_args()
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = ["# Experiment results\n", "Generated by `scripts/plots.py` from "
             f"`{results}/*/*.csv`. Medians over trials unless noted.\n"]
    for name, fn in [("e1", e1), ("e2", e2), ("e3", e3), ("e4", e4), ("e5", e5)]:
        text = fn(read(results, name), out)
        if text:
            parts.append(text)
    parts.append(e5n(read(results, "e5n"), read(results, "e5n_kill"),
                     read(results, "e5n_net"), out))
    profiles = []
    for path in sorted((results / "e6").glob("profile_*.json")):
        # profile_<host>_<run stamp>.json: the stamp ties it to that run's CSV rows
        profiles.append({**json.loads(path.read_text()),
                         "run": "_".join(path.stem.split("_")[-1:])})
    calibrations = [json.loads(p.read_text())
                    for p in sorted((results / "e6").glob("calibration_*.json"))]
    parts.append(e6(read(results, "e6"), profiles, calibrations, out))
    (out / "summary.md").write_text("\n".join(parts))
    print(f"wrote {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
