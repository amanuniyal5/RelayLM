"""Fault tolerance end to end, in one process: coordinator + 3 stages + standby over real
gRPC, tiny model on CPU. One test per guarantee:

- a stage crash mid-generation is recovered, and the output still matches the reference
  token for token, each token delivered once and in order;
- a paused stage (zombie) that resumes after its lease ran out is fenced: nothing it
  sends is accepted, and its heartbeats are rejected;
- a pause shorter than the lease changes nothing;
- a stage that restarts before its lease runs out is noticed and re-configured;
- a first stage the coordinator can't reach is replaced without waiting for its lease;
- a spare that freezes while it is being configured is given up on once its lease runs out;
- with no spare, the coordinator waits until one registers;
- a batch lost without any failure is recovered by the step timeout.
"""

import concurrent.futures as cf
import threading
import time

import pytest

torch = pytest.importorskip("torch")

from relaylm.channels import channel  # noqa: E402
from relaylm.client import generate  # noqa: E402
from relaylm.coordinator.server import Coordinator  # noqa: E402
from relaylm.reference import greedy_generate as hf_generate  # noqa: E402
from relaylm.rpc import relaylm_pb2 as pb  # noqa: E402
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc  # noqa: E402
from relaylm.stage.server import Worker  # noqa: E402
from tests.conftest import make_config  # noqa: E402
from tests.tiny_model import TINY_EOS, load_hf  # noqa: E402

PROMPTS = [[5, 17, 42, 9, 77, 3], [1], [99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88],
           [10, 20, 30], [64, 65]]
MAX_NEW = 48


def wait_for(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class LocalCluster:
    def __init__(self, tiny_ckpt, microbatches=0, step_timeout=30.0, replay="exact",
                 skip=(), lease=0.6, margin=0.2, recovery=None, config=None, **extra):
        self.config = config or make_config(
            tiny_ckpt, heartbeat=0.1, lease=lease, margin=margin, microbatches=microbatches,
            step_timeout=step_timeout, replay=replay, max_new_tokens=MAX_NEW,
            recovery=recovery, **extra)
        self.coordinator = Coordinator(self.config)
        self.coordinator.start()
        self.workers = {}
        for w in self.config.workers:
            if w.id not in skip:
                self.start_worker(w.id)
        assert self.coordinator.ready.wait(timeout=20), "pipeline never configured"
        self.channel = channel(self.config.coordinator.address)   # reconnects quickly
        self.stub = pb_grpc.CoordinatorStub(self.channel)

    def restart_coordinator(self, crash=True, down_s=0.0):
        """Stop the coordinator (like kill -9 with crash=True) and start a new one."""
        self.coordinator.stop(grace=0, crash=crash)
        time.sleep(down_s)
        self.coordinator = Coordinator(self.config)
        self.coordinator.start()
        return self.coordinator

    def start_worker(self, worker_id):
        w = Worker(self.config, worker_id, gpu_name="cpu")
        w.start()
        self.workers[worker_id] = w
        return w

    def crash(self, worker_id):
        """Like kill -9: freeze at once, then tear down without telling anyone."""
        w = self.workers[worker_id]
        w.freeze()
        w.stop(grace=0)

    def status(self):
        return self.stub.Status(pb.StatusRequest())

    def stale_stopped(self):
        """Messages of a fenced epoch stopped anywhere: refused, dropped or abandoned."""
        n = self.status().counters["stale_rejected"]
        for w in self.workers.values():
            st = w.runtime.stats
            n += st["stale_rejected"] + st["stale_dropped"] + st["sends_abandoned"]
        return n

    def close(self):
        self.channel.close()
        for w in self.workers.values():
            w.thaw()
            try:
                w.stop(grace=0)
            except Exception:
                pass
        self.coordinator.stop(grace=0)


@pytest.fixture(scope="module")
def hf(tiny_ckpt):
    return load_hf(tiny_ckpt)


@pytest.fixture(scope="module")
def reference(hf):
    return {tuple(p): hf_generate(hf, p, MAX_NEW, {TINY_EOS})[0] for p in PROMPTS}


@pytest.fixture
def make_cluster(tiny_ckpt, tmp_path):
    made = []

    def make(strategy=None, interval=4, **kw):
        if strategy is not None:
            kw["recovery"] = {"strategy": strategy, "checkpoint_interval": interval,
                              "checkpoint_dir": str(tmp_path / f"ckpt{len(made)}")}
        c = LocalCluster(tiny_ckpt, **kw)
        made.append(c)
        return c

    yield make
    for c in made:
        c.close()


def at_token(n, action):
    """on_token callback that runs `action` once, when token n arrives."""
    fired = threading.Event()

    def callback(event):
        if event.step == n and not fired.is_set():
            fired.set()
            action()

    return callback


def run_all(stub, prompts, on_token=None):
    with cf.ThreadPoolExecutor(len(prompts)) as pool:
        futures = [pool.submit(generate, stub, prompt_token_ids=p, max_new_tokens=MAX_NEW,
                               timeout=120, on_token=on_token) for p in prompts]
        return [f.result() for f in futures]


@pytest.mark.parametrize("microbatches", [1, 3], ids=["mb1", "mb3"])
@pytest.mark.parametrize("victim", ["stage0", "stage1", "stage2"])
def test_stage_crash_mid_generation_output_matches_reference(make_cluster, reference,
                                                             microbatches, victim):
    c = make_cluster(microbatches=microbatches)
    prompt = PROMPTS[0]
    g = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120,
                 on_token=at_token(3, lambda: c.crash(victim)))
    assert g.token_ids == reference[tuple(prompt)]       # client checks order: no repeats
    status = c.status()
    # Attempts that fail before the lease runs out (the dead stage can't be reached) use up
    # epoch numbers, so only "newer" is guaranteed; exactly one recovery completes.
    assert status.epoch >= 2 and len(status.recoveries) == 1
    assert list(status.pipeline) == [("standby" if s == victim else s)
                                     for s in ("stage0", "stage1", "stage2")]
    rec = status.recoveries[-1]
    assert list(rec.replaced) == [f"{victim}->standby"]
    assert rec.replayed_requests == 1 and rec.replayed_tokens >= 3
    assert rec.caught_up and rec.replay_mismatches == 0
    if victim == "stage0" and rec.reason.startswith("first stage did not accept"):
        return   # the coordinator's own send failed: see the test below
    assert f"{victim} lease expired" in rec.reason
    assert rec.detect_s >= c.config.timing.lease_s + c.config.timing.safety_margin_s


def test_concurrent_requests_survive_a_crash(make_cluster, reference):
    c = make_cluster()
    results = run_all(c.stub, PROMPTS * 2, on_token=at_token(5, lambda: c.crash("stage1")))
    for p, g in zip(PROMPTS * 2, results):
        assert g.finish_reason == "length" and g.token_ids == reference[tuple(p)]
    rec = c.status().recoveries[-1]
    assert rec.replayed_requests == len(PROMPTS) * 2 and rec.replay_mismatches == 0
    # Every request's KV cache is released on the stages that serve now.
    live = [c.workers[w].runtime.model for w in c.status().pipeline]
    assert wait_for(lambda: all(len(m.cache) == 0 for m in live), timeout=3)


def test_prefill_replay_mode_also_recovers(make_cluster, reference):
    c = make_cluster(replay="prefill")
    prompt = PROMPTS[2]
    g = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120,
                 on_token=at_token(4, lambda: c.crash("stage2")))
    assert g.token_ids == reference[tuple(prompt)]       # CPU: same numbers either way
    assert c.status().recoveries[-1].caught_up


def test_zombie_resuming_after_its_lease_is_fenced(make_cluster, reference):
    c = make_cluster()
    zombie = c.workers["stage1"]
    epoch2 = threading.Event()

    def pause_until_replaced():
        zombie.freeze()                                   # like SIGSTOP
        threading.Thread(target=lambda: (
            wait_for(lambda: c.coordinator.membership.epoch >= 2, timeout=20),
            time.sleep(0.3),                              # let the new epoch make progress
            epoch2.set(),
            zombie.thaw(),                                # like SIGCONT
        ), daemon=True).start()

    results = run_all(c.stub, PROMPTS, on_token=at_token(4, pause_until_replaced))
    assert epoch2.is_set()
    for p, g in zip(PROMPTS, results):
        assert g.token_ids == reference[tuple(p)]        # nothing stale reached a client
    assert wait_for(zombie.fenced.is_set, timeout=5)     # its heartbeat was rejected
    status = c.status()
    assert "stage1" not in status.pipeline
    assert status.counters["heartbeats_rejected"] >= 1
    assert c.stale_stopped() >= 1                         # its old-epoch work went nowhere
    # The fenced worker refuses everything, even a new epoch.
    ack = zombie.runtime.reconfigure(pb.ReconfigureRequest(epoch=99, worker_id="stage1"))
    assert not ack.accepted and "fenced" in ack.reason


def test_pause_shorter_than_lease_changes_nothing(make_cluster, reference):
    c = make_cluster()
    w = c.workers["stage1"]

    def short_pause():
        w.freeze()
        threading.Timer(0.3, w.thaw).start()             # lease 0.6 s + margin 0.2 s

    prompt = PROMPTS[3]
    g = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120,
                 on_token=at_token(3, short_pause))
    assert g.token_ids == reference[tuple(prompt)]
    status = c.status()
    assert status.epoch == 1 and not status.recoveries and not w.fenced.is_set()


def test_stage_restarted_before_lease_runs_out_is_reconfigured(make_cluster, reference):
    c = make_cluster()

    def restart():
        c.crash("stage1")
        c.start_worker("stage1")                          # new incarnation, same port

    prompt = PROMPTS[0]
    g = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120,
                 on_token=at_token(3, restart))
    assert g.token_ids == reference[tuple(prompt)]
    status = c.status()
    rec = status.recoveries[-1]
    assert rec.reason.startswith("stage1 restarted") and list(rec.replaced) == []
    assert list(status.pipeline) == ["stage0", "stage1", "stage2"]


def test_unreachable_first_stage_is_replaced_without_waiting_for_its_lease(make_cluster,
                                                                          reference):
    c = make_cluster(lease=5.0, margin=0.5)
    first = PROMPTS[3]
    assert generate(c.stub, prompt_token_ids=first, max_new_tokens=MAX_NEW,
                    timeout=60).token_ids == reference[tuple(first)]
    c.crash("stage0")                                     # idle pipeline: next send fails
    start = time.monotonic()
    prompt = PROMPTS[0]
    g = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=60)
    assert g.token_ids == reference[tuple(prompt)]
    assert time.monotonic() - start < 5.0                 # well inside stage0's lease
    status = c.status()
    rec = status.recoveries[-1]
    assert rec.reason.startswith("first stage did not accept")
    assert list(rec.replaced) == ["stage0->standby"]
    assert list(status.pipeline) == ["standby", "stage1", "stage2"]
    # stage0 was replaced, not declared failed: its lease simply hasn't run out yet.
    assert {w.worker_id: w.state for w in status.workers}["stage0"] == "alive"


def test_spare_that_freezes_while_being_configured_is_abandoned(make_cluster, reference):
    c = make_cluster()
    standby = c.workers["standby"]
    configure = standby.runtime.reconfigure

    def freeze_then_configure(req):                       # stops just as it is asked
        standby.freeze()
        return configure(req)

    standby.runtime.reconfigure = freeze_then_configure
    prompt = PROMPTS[2]
    future = cf.ThreadPoolExecutor(1).submit(
        generate, c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120,
        on_token=at_token(3, lambda: c.crash("stage1")))

    def failed():
        return {w.worker_id for w in c.status().workers if w.state == "failed"}

    # Without abandoning, the call to the frozen standby would hold the coordinator for
    # the whole Reconfigure timeout (120 s) and nothing else would be noticed meanwhile.
    assert wait_for(lambda: {"stage1", "standby"} <= failed(), timeout=10)
    c.start_worker("stage1")                              # a spare at last
    g = future.result(timeout=30)
    assert g.token_ids == reference[tuple(prompt)]
    status = c.status()
    rec = status.recoveries[-1]
    assert "stage1 lease expired" in rec.reason and "standby lease expired" in rec.reason
    assert list(rec.replaced) == [] and list(status.pipeline) == ["stage0", "stage1", "stage2"]
    assert rec.wait_s > 0 and len(status.recoveries) == 1


def test_without_a_spare_the_coordinator_waits_for_one(make_cluster, reference):
    c = make_cluster(skip=("standby",))
    prompt = PROMPTS[1]
    future = cf.ThreadPoolExecutor(1).submit(
        generate, c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120,
        on_token=at_token(3, lambda: c.crash("stage2")))
    assert wait_for(lambda: "stage2" in {w.worker_id for w in c.status().workers
                                         if w.state == "failed"}, timeout=10)
    time.sleep(0.5)
    assert not future.done() and c.status().epoch == 1   # stuck, but nothing failed
    c.start_worker("stage2")                              # e.g. restarted by a supervisor
    g = future.result(timeout=60)
    assert g.token_ids == reference[tuple(prompt)]
    assert list(c.status().pipeline) == ["stage0", "stage1", "stage2"]


def test_lost_batch_is_recovered_by_the_step_timeout(make_cluster, reference):
    c = make_cluster(step_timeout=1.5)
    last = c.workers["stage2"].runtime
    real_call = last._call
    dropped = threading.Event()

    def drop_one_result(method, msg, epoch):
        if isinstance(msg, pb.TokenResult) and msg.tokens[0].step == 3 \
                and not dropped.is_set():
            dropped.set()
            return None                                   # lost on the way, nobody died
        return real_call(method, msg, epoch)

    last._call = drop_one_result
    prompt = PROMPTS[4]
    g = generate(c.stub, prompt_token_ids=prompt, max_new_tokens=MAX_NEW, timeout=120)
    assert dropped.is_set()
    assert g.token_ids == reference[tuple(prompt)]
    rec = c.status().recoveries[-1]
    assert rec.reason.startswith("no result for a micro-batch") and list(rec.replaced) == []
