"""Worker membership and leases.

Leases are measured only on the coordinator's monotonic clock; workers' clocks are never
compared. A worker is declared failed once lease + safety margin passes with no heartbeat.

A worker is identified by (worker_id, incarnation). The incarnation changes every time the
process starts, so a restarted worker is a new member, while a paused one that resumes
keeps its old incarnation. Once an incarnation is declared failed it is never accepted
again: a zombie must not quietly rejoin.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable


class WorkerState(str, Enum):
    ALIVE = "alive"
    FAILED = "failed"


class HeartbeatOutcome(str, Enum):
    JOINED = "joined"          # first heartbeat from this worker id
    RESTARTED = "restarted"    # same id, new incarnation
    RENEWED = "renewed"        # ordinary lease renewal
    REJECTED = "rejected"      # this incarnation was already declared failed


@dataclass
class Member:
    worker_id: str
    role: str
    address: str
    gpu_name: str
    incarnation: int
    last_heartbeat: float
    lease_expiry: float
    heartbeats: int = 0
    state: WorkerState = WorkerState.ALIVE
    stats: dict = field(default_factory=dict)


class Membership:
    def __init__(self, lease_s: float, safety_margin_s: float,
                 clock: Callable[[], float] = time.monotonic):
        self.lease_s = lease_s
        self.safety_margin_s = safety_margin_s
        self._clock = clock
        self._lock = threading.Lock()
        self._members: dict[str, Member] = {}
        # Latest installed configuration epoch (0 = not configured yet). Set by the
        # coordinator after every stage accepted it.
        self.epoch = 0

    def heartbeat(self, worker_id: str, role: str, address: str, gpu_name: str,
                  incarnation: int, stats: dict | None = None) -> HeartbeatOutcome:
        now = self._clock()
        with self._lock:
            m = self._members.get(worker_id)
            if m is not None and incarnation < m.incarnation:
                # An older process of this worker (incarnations are start times): a
                # delayed heartbeat from a zombie must not replace the newer member.
                return HeartbeatOutcome.REJECTED
            if m is None or m.incarnation != incarnation:
                outcome = HeartbeatOutcome.JOINED if m is None else HeartbeatOutcome.RESTARTED
                m = Member(worker_id, role, address, gpu_name, incarnation,
                           last_heartbeat=now, lease_expiry=now)
                self._members[worker_id] = m
            elif m.state is WorkerState.FAILED:
                return HeartbeatOutcome.REJECTED
            else:
                outcome = HeartbeatOutcome.RENEWED
            m.last_heartbeat = now
            m.lease_expiry = now + self.lease_s
            m.heartbeats += 1
            if stats:
                m.stats = dict(stats)
            return outcome

    def check_leases(self) -> list[Member]:
        """Mark workers whose lease ran out as failed; return the newly failed ones."""
        now = self._clock()
        failed = []
        with self._lock:
            for m in self._members.values():
                if m.state is WorkerState.ALIVE and now > m.lease_expiry + self.safety_margin_s:
                    m.state = WorkerState.FAILED
                    failed.append(replace(m))
        return failed

    def now(self) -> float:
        return self._clock()

    def snapshot(self) -> tuple[float, list[Member]]:
        """Current clock reading and a copy of every member."""
        with self._lock:
            return self._clock(), [replace(m, stats=dict(m.stats))
                                   for m in self._members.values()]
