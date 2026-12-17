from relaylm.coordinator.membership import HeartbeatOutcome, Membership, WorkerState


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def beat(m, worker="stage0", incarnation=1):
    return m.heartbeat(worker, "stage", "localhost:1", "cpu", incarnation)


def state(m, worker="stage0"):
    _, members = m.snapshot()
    return {x.worker_id: x for x in members}[worker].state


def test_join_then_renew():
    m = Membership(lease_s=2.0, safety_margin_s=0.5, clock=FakeClock())
    assert beat(m) is HeartbeatOutcome.JOINED
    assert beat(m) is HeartbeatOutcome.RENEWED


def test_not_failed_until_lease_plus_margin():
    clock = FakeClock()
    m = Membership(lease_s=2.0, safety_margin_s=0.5, clock=clock)
    beat(m)
    clock.t += 2.4  # past the lease, inside the safety margin
    assert m.check_leases() == []
    clock.t += 0.2  # 2.6 s since the last heartbeat
    assert [x.worker_id for x in m.check_leases()] == ["stage0"]
    assert state(m) is WorkerState.FAILED
    assert m.check_leases() == []  # reported once


def test_heartbeats_keep_worker_alive():
    clock = FakeClock()
    m = Membership(lease_s=2.0, safety_margin_s=0.5, clock=clock)
    for _ in range(10):
        beat(m)
        clock.t += 1.0
        assert m.check_leases() == []


def test_zombie_is_rejected_after_being_declared_failed():
    # A paused worker (SIGSTOP) keeps its incarnation; once failed it may not rejoin.
    clock = FakeClock()
    m = Membership(lease_s=2.0, safety_margin_s=0.5, clock=clock)
    beat(m, incarnation=7)
    clock.t += 10
    m.check_leases()
    assert beat(m, incarnation=7) is HeartbeatOutcome.REJECTED
    assert state(m) is WorkerState.FAILED


def test_restarted_worker_rejoins_with_new_incarnation():
    clock = FakeClock()
    m = Membership(lease_s=2.0, safety_margin_s=0.5, clock=clock)
    beat(m, incarnation=7)
    clock.t += 10
    m.check_leases()
    assert beat(m, incarnation=8) is HeartbeatOutcome.RESTARTED
    assert state(m) is WorkerState.ALIVE


def test_failure_is_per_worker():
    clock = FakeClock()
    m = Membership(lease_s=2.0, safety_margin_s=0.5, clock=clock)
    beat(m, "stage0")
    beat(m, "stage1")
    clock.t += 2.0
    beat(m, "stage1")
    clock.t += 1.0
    assert [x.worker_id for x in m.check_leases()] == ["stage0"]
    assert state(m, "stage1") is WorkerState.ALIVE


def test_late_heartbeat_of_an_older_incarnation_is_refused():
    # A zombie's delayed heartbeat must not displace the restarted (newer) process.
    clock = FakeClock()
    m = Membership(lease_s=2.0, safety_margin_s=0.5, clock=clock)
    beat(m, incarnation=7)
    assert beat(m, incarnation=8) is HeartbeatOutcome.RESTARTED
    assert beat(m, incarnation=7) is HeartbeatOutcome.REJECTED
    assert beat(m, incarnation=8) is HeartbeatOutcome.RENEWED
