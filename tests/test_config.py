from pathlib import Path

import pytest

from relaylm import config as cfg

ROOT = Path(__file__).resolve().parents[1]


def base(**overrides):
    data = {
        "model": {"name": "m"},
        "coordinator": {"host": "localhost", "port": 1},
        "workers": [
            {"id": "s0", "role": "stage", "host": "localhost", "port": 2, "layers": [0, 4]},
            {"id": "s1", "role": "stage", "host": "localhost", "port": 3, "layers": [4, 8]},
            {"id": "sb", "role": "standby", "host": "localhost", "port": 4},
        ],
    }
    data.update(overrides)
    return data


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.toml")))
def test_shipped_configs_load(path):
    config = cfg.load(path)
    assert config.stages[0].layers[0] == 0


def test_local_config_layout():
    config = cfg.load(ROOT / "configs/local.toml")
    assert [w.layers for w in config.stages] == [(0, 8), (8, 16), (16, 24)]
    assert config.worker("standby").role == "standby"
    assert len(config.workers) == 4  # 3 stages + standby fit one 4-GPU node


def test_auto_host_resolves():
    data = base(coordinator={"host": "auto", "port": 1})
    assert cfg.parse(data).coordinator.host not in ("", "auto")


@pytest.mark.parametrize("bad_layers", [[[0, 4], [5, 8]], [[1, 4], [4, 8]], [[0, 4], [4, 4]]])
def test_layer_ranges_must_be_contiguous(bad_layers):
    data = base()
    for w, layers in zip(data["workers"], bad_layers):
        w["layers"] = layers
    with pytest.raises(cfg.ConfigError):
        cfg.parse(data)


def test_duplicate_port_rejected():
    data = base()
    data["workers"][1]["port"] = 2
    with pytest.raises(cfg.ConfigError):
        cfg.parse(data)


def test_lease_must_cover_two_heartbeats():
    with pytest.raises(cfg.ConfigError):
        cfg.parse(base(timing={"heartbeat_interval_s": 1.0, "lease_s": 1.5}))


def test_port_base_renumbers_every_process(monkeypatch):
    monkeypatch.setenv("RELAYLM_PORT_BASE", "31000")
    config = cfg.parse(base())
    assert config.coordinator.port == 31000
    assert [w.port for w in config.workers] == [31001, 31002, 31003]


def test_standby_takes_no_layers():
    data = base()
    data["workers"][2]["layers"] = [0, 8]
    with pytest.raises(cfg.ConfigError):
        cfg.parse(data)
