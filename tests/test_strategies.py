"""Recovery strategies B and C end to end, in one process (tiny model on CPU, real gRPC).

- C: the standby holds every stage's KV checkpoints and the full model; a crashed stage
  is replaced by it, which restores the checkpoint and replays only the steps since.
- After a promotion the next spare (the crashed stage, restarted) becomes the standby,
  without recomputing any KV, and handles a second failure the same way.
- B: the crashed stage is restarted, restores its own checkpoints from local disk, and
  only the steps since then are replayed; the standby is not used.
Every output must still match the reference token for token.
"""

import concurrent.futures as cf
import time

import pytest

torch = pytest.importorskip("torch")

from relaylm.client import generate  # noqa: E402
from tests.test_recovery import (MAX_NEW, PROMPTS, at_token, hf, make_cluster,  # noqa: E402,F401
                                 reference, run_all, wait_for)

K = 4


def standby_is(c, worker_id, timeout=10):
    return wait_for(lambda: c.status().standby == worker_id, timeout=timeout)


def no_fallback(c):
    """No stage lacked the KV it was asked to keep (the coordinator would then replay
    everything: correct, but not the strategy being tested)."""
    assert c.status().counters["kv_fallbacks"] == 0


def test_strategy_c_promotes_the_standby_with_its_checkpoints(make_cluster, reference):
    c = make_cluster(strategy="C", interval=K)
    assert standby_is(c, "standby")
    prompt = PROMPTS[0]
    g = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120,
                 on_token=at_token(10, lambda: c.crash("stage1")))
    assert g.token_ids == reference[tuple(prompt)]
    status = c.status()
    rec = status.recoveries[-1]
    assert rec.strategy == "C" and list(rec.replaced) == ["stage1->standby"]
    assert list(status.pipeline) == ["stage0", "standby", "stage2"]
    # The checkpoint covered at least the prompt and the steps up to a multiple of K, so
    # far fewer than the 10+ generated tokens were recomputed.
    assert rec.kept_tokens >= len(prompt) + 8 and rec.replayed_tokens <= K
    assert rec.caught_up and rec.replay_mismatches == 0
    assert status.standby == ""                           # nobody left to be the standby
    promoted = c.workers["standby"].runtime
    assert promoted.stats["restored_tokens"] == rec.kept_tokens
    no_fallback(c)


def test_restarted_stage_becomes_the_new_standby_and_takes_the_next_failure(make_cluster,
                                                                            reference):
    c = make_cluster(strategy="C", interval=K)
    first = PROMPTS[2]
    g = generate(c.stub, prompt_token_ids=first, max_new_tokens=MAX_NEW, timeout=120,
                 on_token=at_token(6, lambda: c.crash("stage1")))
    assert g.token_ids == reference[tuple(first)]
    c.start_worker("stage1")                              # what the launcher's --restart does
    assert standby_is(c, "stage1")
    new_standby = c.workers["stage1"].runtime
    assert wait_for(lambda: new_standby.stats["preloaded"] == 1, timeout=10)
    assert new_standby.model is None                      # its own stage layers were freed
    armed = c.status().recoveries[-1]
    assert armed.reason == "new standby stage1" and list(armed.replaced) == []

    prompt = PROMPTS[0]
    g = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120,
                 on_token=at_token(9, lambda: c.crash("stage2")))
    assert g.token_ids == reference[tuple(prompt)]
    status = c.status()
    rec = status.recoveries[-1]
    assert list(rec.replaced) == ["stage2->stage1"]
    assert new_standby.stats["layer_loads"] == 0          # nothing read from disk:
    assert new_standby.stats["stages_from_memory"] == 1   # built from what it preloaded
    assert list(status.pipeline) == ["stage0", "standby", "stage1"]
    assert rec.kept_tokens >= len(prompt) + 8 and rec.replay_mismatches == 0
    no_fallback(c)


def test_new_standby_is_armed_without_recomputing_kv(make_cluster, reference):
    c = make_cluster(strategy="C", interval=K)
    c.crash("standby")                                    # idle: nothing to recover
    assert wait_for(lambda: "standby" in {w.worker_id for w in c.status().workers
                                          if w.state == "failed"}, timeout=10)
    prompt = PROMPTS[0]
    pool = cf.ThreadPoolExecutor(1)
    future = pool.submit(generate, c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW,
                         timeout=120, on_token=at_token(5, lambda: c.start_worker("standby")))
    assert future.result().token_ids == reference[tuple(prompt)]
    assert standby_is(c, "standby")
    rec = c.status().recoveries[-1]
    assert rec.reason == "new standby standby"
    # Only the micro-batch in flight is recomputed, never a replay of sent tokens.
    assert rec.replayed_tokens == 0 and rec.replay_mismatches == 0
    no_fallback(c)


def test_strategy_c_with_concurrent_requests(make_cluster, reference):
    c = make_cluster(strategy="C", interval=K, microbatches=3)
    results = run_all(c.stub, PROMPTS * 2, on_token=at_token(12, lambda: c.crash("stage0")))
    for p, g in zip(PROMPTS * 2, results):
        assert g.finish_reason == "length" and g.token_ids == reference[tuple(p)]
    rec = c.status().recoveries[-1]
    assert list(rec.replaced) == ["stage0->standby"] and rec.replay_mismatches == 0
    assert rec.kept_tokens > 0
    no_fallback(c)


@pytest.mark.parametrize("restart_after", [0.1, 1.5], ids=["before-lease", "after-lease"])
def test_strategy_b_restarts_the_stage_from_its_disk_checkpoints(make_cluster, reference,
                                                                 restart_after):
    c = make_cluster(strategy="B", interval=K)

    def crash_and_restart():
        c.crash("stage1")
        time.sleep(restart_after)
        c.start_worker("stage1")                          # new incarnation, same disk

    prompt = PROMPTS[0]
    g = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120,
                 on_token=at_token(10, crash_and_restart))
    assert g.token_ids == reference[tuple(prompt)]
    status = c.status()
    rec = status.recoveries[-1]
    assert rec.strategy == "B" and list(rec.replaced) == []   # same worker, restarted
    assert list(status.pipeline) == ["stage0", "stage1", "stage2"]
    assert rec.kept_tokens >= len(prompt) + 8 and rec.replayed_tokens <= K
    assert rec.replay_mismatches == 0
    assert c.workers["stage1"].runtime.stats["restored_tokens"] == rec.kept_tokens
    assert c.workers["standby"].runtime.model is None      # never used
    no_fallback(c)


def test_strategy_b_with_concurrent_requests(make_cluster, reference):
    c = make_cluster(strategy="B", interval=2, microbatches=3)

    def crash_and_restart():
        c.crash("stage2")
        c.start_worker("stage2")

    results = run_all(c.stub, PROMPTS * 2, on_token=at_token(7, crash_and_restart))
    for p, g in zip(PROMPTS * 2, results):
        assert g.token_ids == reference[tuple(p)]
    rec = c.status().recoveries[-1]
    assert rec.kept_tokens > 0 and rec.replay_mismatches == 0
    no_fallback(c)
