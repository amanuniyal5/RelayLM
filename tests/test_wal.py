"""The write-ahead log: what is replayed after a restart, group commit, torn tails."""

import threading

from relaylm.coordinator import wal


def test_missing_log_is_empty(tmp_path):
    state = wal.load(tmp_path / "none.wal")
    assert state.empty and state.max_epoch == 0 and not state.requests


def test_records_are_replayed(tmp_path):
    path = tmp_path / "c.wal"
    w = wal.WriteAheadLog(path)
    w.append_sync({"t": "run", "run_id": "r1"})
    w.append_sync({"t": "epoch", "epoch": 1, "pipeline": [["s0", 0, 2, 7]], "standby": None})
    w.append({"t": "ok", "epoch": 1})
    w.append_sync({"t": "epoch", "epoch": 2, "pipeline": [["s1", 0, 2, 9]],
                   "standby": ["sb", 3]})          # attempted, never installed
    w.append_sync({"t": "submit", "id": "a", "prompt": [1, 2], "max_new": 5})
    w.append_sync({"t": "submit", "id": "b", "prompt": [3], "max_new": 2})
    w.append({"t": "toks", "items": [["a", 1, 10], ["b", 1, 20]]})
    w.append({"t": "toks", "items": [["a", 2, 11], ["a", 2, 99], ["b", 2, 21]]})  # repeat
    w.append({"t": "fin", "id": "b", "reason": "length", "error": ""})
    w.close()

    state = wal.load(path)
    assert state.run_id == "r1" and state.max_epoch == 2 and state.installed_epoch == 1
    assert state.pipeline == [["s0", 0, 2, 7]] and state.standby is None
    a, b = state.requests["a"], state.requests["b"]
    assert a.generated == [10, 11] and not a.finished
    assert b.generated == [20, 21] and b.finished and b.reason == "length"


def test_torn_tail_is_cut(tmp_path):
    path = tmp_path / "c.wal"
    w = wal.WriteAheadLog(path)
    w.append_sync({"t": "run", "run_id": "r1"})
    w.append_sync({"t": "submit", "id": "a", "prompt": [1], "max_new": 5})
    w.close()
    good = path.stat().st_size
    with open(path, "ab") as f:
        f.write(b'1234abcd\t{"t": "toks", "items": [["a", 1, 4]]}\n')   # bad checksum
        f.write(b'00000000\t{"t": "to')                                   # half a line
    state = wal.load(path)
    assert state.torn_bytes > 0 and state.requests["a"].generated == []
    assert path.stat().st_size == good                  # the next writes follow good data
    w = wal.WriteAheadLog(path)
    w.append_sync({"t": "toks", "items": [["a", 1, 4]]})
    w.close()
    assert wal.load(path).requests["a"].generated == [4]


def test_group_commit_and_durability_callbacks(tmp_path):
    w = wal.WriteAheadLog(tmp_path / "c.wal")
    done = []
    lock = threading.Lock()

    def add(i):
        for j in range(50):
            w.append({"t": "toks", "items": [[f"r{i}", j + 1, j]]},
                     lambda i=i, j=j: (lock.acquire(), done.append((i, j)), lock.release()))

    threads = [threading.Thread(target=add, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    w.append_sync({"t": "ok", "epoch": 1})
    w.close()
    assert len(done) == 200
    for i in range(4):                                   # each writer's records in order
        assert [j for x, j in done if x == i] == list(range(50))
    assert w.stats["records"] == 201 and w.stats["writes"] < 201   # fsyncs were shared


def test_abandon_drops_unwritten_records(tmp_path):
    path = tmp_path / "c.wal"
    w = wal.WriteAheadLog(path)
    w.append_sync({"t": "run", "run_id": "r1"})
    w.abandon()
    w.append({"t": "submit", "id": "late", "prompt": [1], "max_new": 1})
    assert "late" not in wal.load(path).requests


def test_write_failure_is_reported_and_nothing_becomes_durable(tmp_path):
    failed, durable = threading.Event(), threading.Event()
    log = wal.WriteAheadLog(tmp_path / "w.log", on_failure=lambda e: failed.set())

    class FullDisk:
        def write(self, data):
            raise OSError(28, "No space left on device")

        def flush(self):
            pass

        def close(self):
            pass

    real, log._file = log._file, FullDisk()
    try:
        log.append({"t": "toks", "items": [["a", 1, 5]]}, durable.set)
        assert failed.wait(2), "the failure was not reported"
        assert isinstance(log.failed, OSError) and not durable.is_set()
    finally:
        log.close()
        real.close()
