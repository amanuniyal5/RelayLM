"""Coordinator restart with the write-ahead log, in one process (tiny model, real gRPC).

The coordinator is stopped like kill -9 (records not yet written are lost) and a new one
starts from the log. Clients resume their streams with resume_from_step. Every output
must still match the reference, each token delivered once and in order.
"""

import concurrent.futures as cf
import threading

import pytest

torch = pytest.importorskip("torch")

from relaylm.client import generate  # noqa: E402
from relaylm.coordinator import wal  # noqa: E402
from tests.test_recovery import (MAX_NEW, PROMPTS, at_token, hf, make_cluster,  # noqa: E402,F401
                                 reference, wait_for)


@pytest.fixture
def logged(make_cluster, tmp_path):
    def make(**kw):
        return make_cluster(coordinator={"wal": str(tmp_path / "coordinator.wal")}, **kw)
    return make


def restart_in_background(c, **kw):
    done = threading.Event()

    def go():
        c.restart_coordinator(**kw)
        done.set()

    return lambda: threading.Thread(target=go, daemon=True).start(), done


def test_restart_mid_generation_continues_where_the_log_says(logged, reference):
    c = logged()
    epoch_before = c.status().epoch
    restart, done = restart_in_background(c)
    prompt = PROMPTS[0]
    g = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120,
                 resume=True, on_token=at_token(10, restart))
    assert done.is_set() and g.resumes >= 1
    assert g.token_ids == reference[tuple(prompt)]       # the client checks order
    status = c.status()
    assert status.epoch > epoch_before
    rec = status.recoveries[-1]
    assert rec.reason == "coordinator restarted" and list(rec.replaced) == []
    # Every stage still runs the same incarnation, so all KV was kept: only the step in
    # flight when the coordinator died is computed again, and nothing is replayed.
    assert rec.kept_tokens >= len(prompt) + 9 and rec.replayed_tokens == 0


def test_restart_with_concurrent_requests(logged, reference):
    c = logged(microbatches=3)
    restart, _ = restart_in_background(c)
    prompts = PROMPTS * 2
    with cf.ThreadPoolExecutor(len(prompts)) as pool:
        futures = [pool.submit(generate, c.stub, prompt_token_ids=p, max_new_tokens=MAX_NEW,
                               timeout=120, resume=True,
                               on_token=at_token(8, restart) if i == 0 else None)
                   for i, p in enumerate(prompts)]
        results = [f.result() for f in futures]
    for p, g in zip(prompts, results):
        assert g.finish_reason == "length" and g.token_ids == reference[tuple(p)]


def test_stage_lost_while_the_coordinator_was_down_is_replaced(logged, reference):
    c = logged()

    def restart_without_stage1():
        c.crash("stage1")
        c.restart_coordinator()

    prompt = PROMPTS[2]
    g = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120,
                 resume=True,
                 on_token=at_token(6, lambda: threading.Thread(target=restart_without_stage1,
                                                               daemon=True).start()))
    assert g.token_ids == reference[tuple(prompt)]
    status = c.status()
    assert list(status.pipeline) == ["stage0", "standby", "stage2"]
    rec = status.recoveries[-1]
    assert "coordinator restarted" in rec.reason and list(rec.replaced) == ["stage1->standby"]


def test_finished_request_is_answered_from_the_log(logged, reference):
    c = logged()
    prompt = PROMPTS[3]
    first = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=60,
                     request_id="done-1")
    c.restart_coordinator()
    assert wait_for(lambda: c.coordinator.ready.is_set(), timeout=10)
    again = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=60,
                     request_id="done-1")             # resubmitted: not computed again
    assert again.token_ids == first.token_ids == reference[tuple(prompt)]
    assert c.coordinator.scheduler.stats["batches"] == 0


def test_log_records_every_epoch_before_it_is_used(logged, reference, tmp_path):
    c = logged()
    c.crash("stage2")
    assert wait_for(lambda: len(c.status().recoveries) == 1, timeout=10)
    prompt = PROMPTS[1]
    generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=60)
    state = wal.load(tmp_path / "coordinator.wal")
    assert state.max_epoch >= c.status().epoch == state.installed_epoch
    assert [w for w, *_ in state.pipeline] == list(c.status().pipeline)
