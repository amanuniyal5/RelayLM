"""KV checkpoint stores and the KV cache operations recovery uses: cut, copy out, load."""

import pytest

torch = pytest.importorskip("torch")

from relaylm.model.kv_cache import KVCache  # noqa: E402
from relaylm.stage.checkpoints import DiskStore, RamStore, from_records, to_records  # noqa: E402

LAYERS, HEADS, DIM = 3, 2, 4
RANGE = (4, 7)


def kv(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(LAYERS, HEADS, n, DIM, generator=g),
            torch.randn(LAYERS, HEADS, n, DIM, generator=g))


def records(n, seed=0):
    return to_records(*kv(n, seed))


def test_records_round_trip():
    keys, values = kv(5)
    k2, v2 = from_records(to_records(keys, values))
    assert torch.equal(k2, keys) and torch.equal(v2, values)


def test_cache_cut_copy_and_load_are_exact():
    cache = KVCache(LAYERS, HEADS, DIM, "cpu", torch.float32)
    keys, values = kv(10)
    cache.start("a")
    for li in range(LAYERS):
        cache.append("a", li, keys[li][None, :, :6], values[li][None, :, :6])
        cache.append("a", li, keys[li][None, :, 6:], values[li][None, :, 6:])
    k, v = cache.export("a", 2, 10)
    assert torch.equal(k, keys[:, :, 2:]) and torch.equal(v, values[:, :, 2:])

    cache.truncate("a", 7)
    assert cache.length("a") == 7
    with pytest.raises(ValueError):
        cache.truncate("a", 8)                   # can't keep what it no longer has
    with pytest.raises(ValueError):
        cache.export("a", 0, 8)

    other = KVCache(LAYERS, HEADS, DIM, "cpu", torch.float32)
    other.load("b", *cache.export("a", 0, 7))
    assert other.length("b") == 7
    for li in range(LAYERS):
        k_all, v_all = other.append("b", li, keys[li][None, :, 7:8], values[li][None, :, 7:8])
        assert torch.equal(k_all[0], keys[li][:, :8]) and torch.equal(v_all[0], values[li][:, :8])


@pytest.fixture(params=["ram", "disk"])
def store(request, tmp_path):
    if request.param == "ram":
        s = RamStore()
        s.set_run("run1")
        s.list_ = lambda layers: s.list(layers)
        s.read_ = lambda layers, rid, n: s.read(layers, rid, n)
    else:
        s = DiskStore(tmp_path, "stage1", HEADS, DIM)
        s.set_run("run1")
        s.list_ = lambda layers: s.list(layers, "run1")
        s.read_ = lambda layers, rid, n: s.read(layers, rid, n, "run1")
    return s


def test_store_keeps_a_prefix(store):
    full = records(12)
    assert store.put(RANGE, "a", 0, full[:5]) == 5
    assert store.put(RANGE, "a", 5, full[5:9]) == 9
    assert store.put(RANGE, "a", 11, full[11:]) == 9       # a gap: refused
    assert store.list_(RANGE) == {"a": 9}
    assert torch.equal(store.read_(RANGE, "a", 9), full[:9])
    assert store.read_(RANGE, "a", 10) is None              # never more than held


def test_overlapping_piece_replaces_the_tail(store):
    first, second = records(8, seed=1), records(8, seed=2)
    store.put(RANGE, "a", 0, first)
    assert store.put(RANGE, "a", 3, second[3:5]) == 5       # recomputed after a recovery
    got = store.read_(RANGE, "a", 5)
    assert torch.equal(got[:3], first[:3]) and torch.equal(got[3:], second[3:5])


def test_requests_and_ranges_are_separate(store):
    store.put(RANGE, "a", 0, records(4))
    store.put(RANGE, "b", 0, records(2))
    store.put((0, 3), "a", 0, records(6))
    assert store.list_(RANGE) == {"a": 4, "b": 2}
    store.drop(["a"])
    assert store.list_(RANGE) == {"b": 2} and store.list_((0, 3)) == {}


def test_disk_checkpoints_outlive_the_process(tmp_path):
    full = records(6)
    DiskStore(tmp_path, "stage1", HEADS, DIM).set_run("run1")
    first = DiskStore(tmp_path, "stage1", HEADS, DIM)
    first.set_run("run1")
    first.put(RANGE, "req/1", 0, full)
    restarted = DiskStore(tmp_path, "stage1", HEADS, DIM)   # a new process, nothing set
    assert restarted.list(RANGE, "run1") == {"req/1": 6}
    assert torch.equal(restarted.read(RANGE, "req/1", 6, "run1"), full)
    assert restarted.list(RANGE, "other-run") == {}


def test_torn_last_record_is_ignored(tmp_path):
    s = DiskStore(tmp_path, "stage1", HEADS, DIM)
    s.set_run("run1")
    s.put(RANGE, "a", 0, records(4))
    path = next((tmp_path / "stage1" / "run1").iterdir())
    with open(path, "ab") as f:
        f.write(b"\0" * 10)                                 # killed mid-write
    assert s.list(RANGE, "run1") == {"a": 4}
    assert s.put(RANGE, "a", 4, records(1)) == 5            # continues after the last whole one


def test_new_run_deletes_old_checkpoints(tmp_path):
    s = DiskStore(tmp_path, "stage1", HEADS, DIM)
    s.set_run("run1")
    s.put(RANGE, "a", 0, records(4))
    s.set_run("run2")
    assert s.list(RANGE, "run1") == {} and not (tmp_path / "stage1" / "run1").exists()
    s.put(RANGE, "a", 0, records(2))
    s.put(RANGE, "b", 0, records(2))
    s.retain(["b"])
    assert s.list(RANGE, "run2") == {"b": 2}


def test_ram_store_forgets_other_runs():
    s = RamStore()
    s.set_run("run1")
    s.put(RANGE, "a", 0, records(3))
    s.set_run("run2")
    assert s.list(RANGE) == {}
