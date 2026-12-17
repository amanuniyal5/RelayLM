"""The coordinator's write-ahead log, so a restarted coordinator can carry on.

One record per line: a CRC-32 of the JSON, a tab, the JSON. Records:

  run      the run id (first record)            {"t": "run", "run_id"}
  epoch    an epoch about to be installed       {"t": "epoch", "epoch", "pipeline", "standby"}
  ok       that epoch was installed             {"t": "ok", "epoch"}
  submit   a request was accepted               {"t": "submit", "id", "prompt", "max_new"}
  toks     tokens of one micro-batch            {"t": "toks", "items": [[id, step, token], ...]}
  fin      a request finished                   {"t": "fin", "id", "reason", "error"}

Ordering rules (correction 6 and 8 of the plan):
- An epoch is durable before any Reconfigure carries it, so a restarted coordinator never
  hands out an epoch number twice.
- A request is durable before the client's stream starts.
- Tokens use group commit: everything that arrived while the previous fsync ran goes out
  in one write and one fsync. A token reaches the client only after it is durable, so the
  log always holds at least what any client has seen.

A crash can leave a torn last line; loading stops at the first line whose CRC doesn't
match and cuts the file there.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

log = logging.getLogger("wal")


@dataclass
class LoggedRequest:
    id: str
    prompt: list[int]
    max_new: int
    generated: list[int] = field(default_factory=list)
    finished: bool = False
    reason: str = ""
    error: str = ""


@dataclass
class LogState:
    run_id: str = ""
    max_epoch: int = 0
    installed_epoch: int = 0
    pipeline: list = field(default_factory=list)     # [[worker, start, end, incarnation]]
    standby: list | None = None                      # [worker, incarnation]
    requests: dict[str, LoggedRequest] = field(default_factory=dict)
    records: int = 0
    torn_bytes: int = 0

    @property
    def empty(self) -> bool:
        return not self.run_id


def _encode(record: dict) -> bytes:
    body = json.dumps(record, separators=(",", ":"))
    return f"{zlib.crc32(body.encode()):08x}\t{body}\n".encode()


def load(path: str | Path) -> LogState:
    """Read the log, apply every record, and cut off a torn tail."""
    path = Path(path)
    state = LogState()
    if not path.exists():
        return state
    data = path.read_bytes()
    good = 0
    epochs: dict[int, dict] = {}
    for line in data.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        try:
            crc, body = line[:-1].decode().split("\t", 1)
            if int(crc, 16) != zlib.crc32(body.encode()):
                break
            rec = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            break
        good += len(line)
        state.records += 1
        t = rec["t"]
        if t == "run":
            state.run_id = rec["run_id"]
        elif t == "epoch":
            state.max_epoch = max(state.max_epoch, rec["epoch"])
            epochs[rec["epoch"]] = rec
        elif t == "ok":
            e = epochs.get(rec["epoch"])
            if e is not None and rec["epoch"] >= state.installed_epoch:
                state.installed_epoch = rec["epoch"]
                state.pipeline, state.standby = e["pipeline"], e.get("standby")
        elif t == "submit":
            state.requests.setdefault(rec["id"], LoggedRequest(rec["id"], rec["prompt"],
                                                               rec["max_new"]))
        elif t == "toks":
            for rid, step, token in rec["items"]:
                r = state.requests.get(rid)
                if r is not None and step == len(r.generated) + 1:
                    r.generated.append(token)
        elif t == "fin":
            r = state.requests.get(rec["id"])
            if r is not None:
                r.finished, r.reason, r.error = True, rec["reason"], rec.get("error", "")
    state.torn_bytes = len(data) - good
    if state.torn_bytes:
        log.warning("%s: cutting a torn tail of %d bytes", path, state.torn_bytes)
        with open(path, "r+b") as f:
            f.truncate(good)
    return state


class WriteAheadLog:
    """Appends records from any thread; one writer thread does the writes and fsyncs."""

    def __init__(self, path: str | Path, fsync: bool = True,
                 on_failure: Callable[[BaseException], None] | None = None):
        self.path = Path(path)
        # Called once, on the writer thread, if a write or fsync fails. The writer then
        # stops: nothing after the failure becomes durable, so nothing becomes visible.
        self.on_failure = on_failure
        self.failed: BaseException | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        self._file = open(self.path, "ab")
        self._q: queue.Queue = queue.Queue()
        self._closed = False
        self._abandoned = False
        self.stats = {"records": 0, "writes": 0, "bytes": 0, "fsync_s": 0.0}
        self._thread = threading.Thread(target=self._loop, name="wal", daemon=True)
        self._thread.start()

    def append(self, record: dict, on_durable: Callable[[], None] | None = None) -> None:
        """Queue a record; on_durable runs on the writer thread once it is on disk."""
        self._q.put((_encode(record), on_durable))

    def append_sync(self, record: dict, timeout: float = 30.0) -> None:
        """Append and wait until the record is on disk."""
        done = threading.Event()
        self.append(record, done.set)
        if not done.wait(timeout):
            raise TimeoutError("write-ahead log did not sync in time")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._q.put(None)
            self._thread.join(timeout=10)
            self._file.close()

    def abandon(self) -> None:
        """Stop without writing what is still queued, like a crash (tests)."""
        self._abandoned = True
        self.close()

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            batch = [item]
            stop = False
            while True:            # group commit: take everything already waiting
                try:
                    nxt = self._q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    stop = True
                    break
                batch.append(nxt)
            if self._abandoned:
                return
            data = b"".join(line for line, _ in batch)
            try:
                self._file.write(data)
                self._file.flush()
                if self.fsync:
                    start = time.perf_counter()
                    os.fsync(self._file.fileno())
                    self.stats["fsync_s"] += time.perf_counter() - start
            except Exception as e:
                self.failed = e
                log.critical("write-ahead log %s: write failed, %d records not durable: %s",
                             self.path, len(batch), e)
                if self.on_failure is not None:
                    self.on_failure(e)
                return
            self.stats["records"] += len(batch)
            self.stats["writes"] += 1
            self.stats["bytes"] += len(data)
            for _, callback in batch:
                if callback is not None:
                    try:
                        callback()
                    except Exception:
                        log.exception("callback after a log write failed")
            if stop:
                return
