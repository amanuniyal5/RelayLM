"""Real processes, real signals: kill -9 a stage, then SIGSTOP/SIGCONT another past its
lease. The launcher's supervisor restarts whatever exits, so killed and fenced workers
come back as spares."""

import signal
import time

import pytest

from relaylm import faults
from relaylm.client import generate, stub_for
from relaylm.launch import Cluster, query_status
from tests.conftest import config_dict, free_ports, to_toml

PROMPT = [5, 17, 42, 9, 77, 3]
PROMPTS = [PROMPT, [1], [10, 20, 30], [64, 65]]
MAX_NEW = 48


def wait_for(predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def at_token(n, action):
    fired = []

    def callback(event):
        if event.step == n and not fired:
            fired.append(True)
            action()

    return callback


def spare_alive(address, name):
    status = query_status(address)
    alive = {w.worker_id for w in status.workers if w.state == "alive"}
    return name in alive and name not in status.pipeline


@pytest.mark.integration
def test_kill_and_zombie_with_real_processes(tmp_path, tiny_ckpt):
    import concurrent.futures as cf

    from relaylm.reference import greedy_generate
    from tests.tiny_model import TINY_EOS, load_hf

    hf = load_hf(tiny_ckpt)
    ref = {tuple(p): greedy_generate(hf, p, MAX_NEW, {TINY_EOS})[0] for p in PROMPTS}
    config = tmp_path / "cluster.toml"
    config.write_text(to_toml(config_dict(tiny_ckpt, heartbeat=0.1, lease=0.8, margin=0.2,
                                          ports=free_ports(5),
                                          max_new_tokens=MAX_NEW)))
    plan = faults.FaultPlan(seed=7)

    with Cluster(config, log_dir=tmp_path / "logs", quiet=True, restart=True) as cluster:
        ready, crashed = cluster.wait_ready(120)
        assert ready, f"not ready, crashed: {crashed}"
        stub = stub_for(cluster.address)

        # 1. kill -9 a seeded stage after a seeded number of tokens.
        victim = plan.victim(["stage0", "stage1", "stage2"])
        g = generate(stub, prompt_token_ids=PROMPT, max_new_tokens=MAX_NEW, timeout=120,
                     on_token=at_token(plan.after_tokens(2, 10),
                                       lambda: cluster.signal(victim, signal.SIGKILL)))
        assert g.token_ids == ref[tuple(PROMPT)]
        status = query_status(cluster.address)
        assert victim not in status.pipeline and "standby" in status.pipeline
        assert wait_for(lambda: spare_alive(cluster.address, victim), 60), "no restart"
        assert (victim, -signal.SIGKILL) in cluster.restarts

        # 2. Pause the promoted standby past its lease, resume it once it was replaced.
        epoch_before = status.epoch
        zombie = "standby"

        def pause():
            cluster.signal(zombie, signal.SIGSTOP)

        with cf.ThreadPoolExecutor(len(PROMPTS)) as pool:
            futures = [pool.submit(generate, stub, prompt_token_ids=p, max_new_tokens=MAX_NEW,
                                   timeout=120, on_token=at_token(4, pause) if p is PROMPT
                                   else None) for p in PROMPTS]
            assert wait_for(lambda: query_status(cluster.address).epoch > epoch_before, 30)
            time.sleep(0.5)
            cluster.signal(zombie, signal.SIGCONT)
            results = [f.result() for f in futures]
        for p, g in zip(PROMPTS, results):
            assert g.token_ids == ref[tuple(p)]
        # The zombie learned it was fenced from its rejected heartbeat and exited (code 3).
        assert wait_for(lambda: (zombie, 3) in cluster.restarts, 30), cluster.restarts
        status = query_status(cluster.address)
        assert zombie not in status.pipeline and victim in status.pipeline
        assert status.counters["heartbeats_rejected"] >= 1
        assert len(status.recoveries) >= 2
