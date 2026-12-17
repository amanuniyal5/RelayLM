"""The launcher starts real processes that load the (tiny) model and configure a pipeline."""

import socket
import subprocess
import sys

import pytest

from relaylm import launch
from tests.conftest import config_dict, free_ports, to_toml


def run_launcher(tmp_path, tiny_ckpt, ports, duration="3"):
    config = tmp_path / "cluster.toml"
    config.write_text(to_toml(config_dict(tiny_ckpt, heartbeat=0.2, lease=1.0, margin=0.3,
                                          ports=ports)))
    return subprocess.run(
        [sys.executable, "-m", "relaylm.launch", "--config", str(config), "--duration", duration,
         "--check", "--log-dir", str(tmp_path / "logs")],
        capture_output=True, text=True, timeout=120,
    )


@pytest.mark.integration
def test_launcher_check_passes(tmp_path, tiny_ckpt):
    result = run_launcher(tmp_path, tiny_ckpt, free_ports(5))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "pipeline ready" in result.stdout
    assert "cluster check: PASS" in result.stdout
    assert "epoch 1" in result.stdout
    assert "registered with coordinator" in (tmp_path / "logs/stage0.log").read_text()


@pytest.mark.integration
def test_launcher_check_fails_when_a_worker_crashes(tmp_path, tiny_ckpt):
    ports = free_ports(5)
    with socket.socket() as busy:  # stage1 cannot bind its port and exits
        busy.bind(("", ports[2]))
        busy.listen()
        result = run_launcher(tmp_path, tiny_ckpt, ports)
    assert result.returncode == 1
    assert "stage1 exited early" in result.stdout
    assert "cluster check: FAIL" in result.stdout


def test_gpu_index_picks_from_visible_devices():
    from relaylm.config import WorkerConfig

    w = WorkerConfig(id="s", role="stage", host="h", port=1, gpu=2, layers=(0, 1))
    assert launch.gpu_env(w, {"CUDA_VISIBLE_DEVICES": "4,5,6,7"})["CUDA_VISIBLE_DEVICES"] == "6"
    assert launch.gpu_env(w, {})["CUDA_VISIBLE_DEVICES"] == "2"


class FakeProc:
    def __init__(self, code=None):
        self.returncode = code

    def poll(self):
        return self.returncode


def test_fenced_worker_is_not_a_startup_crash_when_supervised(tmp_path, tiny_ckpt):
    """Heavy heartbeat loss can get a worker fenced before the pipeline is ready. It exits
    with EXIT_FENCED and the supervisor restarts it, so wait_ready must keep waiting."""
    config = tmp_path / "cluster.toml"
    config.write_text(to_toml(config_dict(tiny_ckpt)))
    c = launch.Cluster(config, log_dir=tmp_path / "logs", restart=True)
    c.procs = {"stage0": FakeProc(), "stage1": FakeProc(launch.cfg.EXIT_FENCED)}
    assert c._crashed(0) == ["stage1"]                 # no supervisor yet: it stays down
    c._supervisor = object()
    assert c._crashed(0) == []
    c.restarts.append(("stage1", launch.cfg.EXIT_FENCED))
    assert c._crashed(0) == []
    c.restarts.append(("stage0", 1))                   # a crash the supervisor already restarted
    assert c._crashed(0) == ["stage0"]
    assert c._crashed(2) == []
