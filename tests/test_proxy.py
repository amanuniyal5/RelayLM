"""The delay/drop proxy and coordinator step retries, end to end in one process.

With messages delayed or silently dropped between stages and on the way back to the
coordinator, outputs must still match the reference, with each token delivered once and
in order. Drops are repaired by resending the micro-batch, without a reconfiguration.
"""

import pytest

torch = pytest.importorskip("torch")

from relaylm import config as cfg  # noqa: E402
from relaylm.client import generate  # noqa: E402
from relaylm.proxy import ProxyGroup  # noqa: E402
from tests.conftest import make_config  # noqa: E402
from tests.test_recovery import (MAX_NEW, PROMPTS, LocalCluster, hf, reference,  # noqa: E402,F401
                                 run_all)

TARGETS = ["stage1", "stage2", "coordinator"]


@pytest.fixture
def proxied(tiny_ckpt):
    made = []

    def make(delay_ms=0.0, jitter_ms=0.0, drop=0.0, retry_after=0.3, seed=1, microbatches=0):
        proxy = {"targets": TARGETS, "port_offset": 7, "delay_ms": delay_ms,
                 "jitter_ms": jitter_ms, "drop": drop, "seed": seed}
        config = make_config(tiny_ckpt, heartbeat=0.1, lease=0.6, margin=0.2, proxy=proxy,
                             timing={"retry_after_s": retry_after}, max_new_tokens=MAX_NEW,
                             microbatches=microbatches)
        group = ProxyGroup(config).start()            # listening before anyone connects
        c = LocalCluster(tiny_ckpt, config=config)
        made.append((c, group))
        return c, group

    yield make
    for c, group in made:
        c.close()
        group.stop()


def test_config_points_at_the_proxy(tiny_ckpt):
    config = make_config(tiny_ckpt, proxy={"targets": ["stage1", "coordinator"],
                                           "port_offset": 100})
    s1, s2 = config.worker("stage1"), config.worker("stage2")
    assert s1.address == f"localhost:{s1.port + 100}" and s1.direct_address.endswith(str(s1.port))
    assert s2.address == s2.direct_address
    assert config.coordinator.address.endswith(str(config.coordinator.port + 100))
    with pytest.raises(cfg.ConfigError):
        make_config(tiny_ckpt, proxy={"targets": ["nobody"]})


def test_no_faults_changes_nothing(proxied, reference):
    c, group = proxied()
    for p in PROMPTS[:2]:
        g = generate(c.stub, prompt_token_ids=p, max_new_tokens=MAX_NEW, timeout=60)
        assert g.token_ids == reference[tuple(p)]
    forwarded = group.stats()["stage1"]["Forward"]["forwarded"]
    assert forwarded >= 2 * MAX_NEW                       # everything went through it


def test_delayed_messages_keep_outputs_exact(proxied, reference):
    c, group = proxied(delay_ms=5, jitter_ms=4, retry_after=5.0, microbatches=3)
    results = run_all(c.stub, PROMPTS)
    for p, g in zip(PROMPTS, results):
        assert g.token_ids == reference[tuple(p)]
    status = c.status()
    assert not status.recoveries and status.counters["retries"] == 0


def test_dropped_messages_are_resent_without_reconfiguring(proxied, reference):
    c, group = proxied(drop=0.05, retry_after=0.3, microbatches=3)
    results = run_all(c.stub, PROMPTS)
    for p, g in zip(PROMPTS, results):
        assert g.token_ids == reference[tuple(p)]
    status = c.status()
    dropped = sum(m["dropped"] for target in group.stats().values() for m in target.values())
    assert dropped >= 1 and status.counters["retries"] >= 1
    assert not status.recoveries and status.epoch == 1
    # The repeated batches were recomputed by stages that had already applied them, or
    # answered twice and the second answer refused: never applied twice.
    repeats = sum(w.runtime.stats["repeats"] for w in c.workers.values())
    assert repeats + status.counters["duplicates_rejected"] >= 1
