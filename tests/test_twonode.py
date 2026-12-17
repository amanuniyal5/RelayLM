"""Two machines: the tail agent's protocol, and one cluster split across two launchers.

On one machine "the other host" is 127.0.0.2: still loopback, but a different address,
so each launcher starts only the processes placed on its own host.
"""

import os
import stat
import threading

import grpc
import pytest

from relaylm import twonode
from relaylm.client import generate
from relaylm.launch import Cluster
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc
from tests.conftest import config_dict, free_ports, to_toml

OTHER = "127.0.0.2"


def start_agent(directory):
    agent = twonode.Agent(directory)
    result = {}
    thread = threading.Thread(target=lambda: result.setdefault("code",
                                                               agent.serve(wait_for_head_s=30)),
                              daemon=True)
    thread.start()
    return agent, thread, result


def test_agent_answers_the_head_and_exits_when_told(tmp_path):
    agent, thread, result = start_agent(tmp_path)
    peer = twonode.Peer(tmp_path, wait_s=10)
    try:
        assert stat.S_IMODE(os.stat(tmp_path / twonode.TAIL_FILE).st_mode) == 0o600
        net = peer.netcheck(pings=5, megabytes=16)
        assert net["rtt_ms_p50"] > 0 and net["throughput_mb_s"] > 0
        with pytest.raises(RuntimeError, match="no cluster running"):
            peer.signal("stage1", 9)
        with pytest.raises(RuntimeError, match="unknown op"):
            peer.call("frobnicate")
        with pytest.raises(RuntimeError, match="without a profile command"):
            peer.profile(tmp_path / "p.json")
        assert peer.restarts() == []
    finally:
        peer.close()
    thread.join(timeout=10)
    assert result["code"] == 0


def test_a_connection_without_the_key_is_refused_and_the_agent_keeps_waiting(tmp_path):
    from multiprocessing import AuthenticationError
    from multiprocessing.connection import Client
    import json

    agent, thread, result = start_agent(tmp_path)
    peer = None
    try:
        while not (tmp_path / twonode.TAIL_FILE).exists():
            thread.join(0.05)
        info = json.loads((tmp_path / twonode.TAIL_FILE).read_text())
        with pytest.raises(AuthenticationError):
            Client((info["host"], info["port"]), authkey=b"wrong key")
        peer = twonode.Peer(tmp_path, wait_s=10)
        assert peer.call("ping")["ok"]
    finally:
        if peer:
            peer.close()
    thread.join(timeout=10)
    assert result["code"] == 0


def test_a_second_agent_in_the_same_directory_is_the_one_reached(tmp_path):
    for _ in range(2):          # the first agent's announcement must not outlive it
        agent, thread, result = start_agent(tmp_path)
        peer = twonode.Peer(tmp_path, wait_s=10)
        assert peer.call("ping")["ok"]
        peer.close()
        thread.join(timeout=10)
        assert result["code"] == 0
        assert not (tmp_path / twonode.TAIL_FILE).exists()


@pytest.mark.integration
def test_one_cluster_across_two_launchers(tmp_path, tiny_ckpt):
    data = config_dict(tiny_ckpt, heartbeat=0.1, lease=1.0, margin=0.3,
                       ports=free_ports(5))
    for w in data["workers"]:
        if w["id"] in ("stage2", "standby"):
            w["host"] = OTHER
    config = tmp_path / "cluster.toml"
    config.write_text(to_toml(data))

    agent, thread, _ = start_agent(tmp_path / "rendezvous")
    peer = twonode.Peer(tmp_path / "rendezvous", wait_s=10)
    head = Cluster(config, log_dir=tmp_path / "head", quiet=True, only_hosts={"localhost"})
    try:
        head.start()
        assert sorted(head.procs) == ["coordinator", "stage0", "stage1"]
        assert peer.start(config, tmp_path / "tail", hosts=[OTHER]) == ["stage2", "standby"]
        ready, crashed = head.wait_ready(120)
        assert ready, crashed
        with grpc.insecure_channel(head.address) as ch:
            out = generate(pb_grpc.CoordinatorStub(ch), prompt_token_ids=[5, 17, 42],
                           max_new_tokens=8, timeout=60)
        assert out.finish_reason in ("length", "eos") and out.token_ids
        peer.stop()
    finally:
        head.stop()
        peer.close()
    thread.join(timeout=10)


def test_a_session_stops_its_own_processes_when_the_tail_cannot_start(tmp_path, tiny_ckpt,
                                                                      monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import experiments

    config = tmp_path / "cluster.toml"
    config.write_text(to_toml(config_dict(tiny_ckpt, heartbeat=0.1, lease=1.0, margin=0.3,
                                          ports=free_ports(5))))

    class BrokenTail:
        host = OTHER
        stopped = False

        def start(self, *args, **kwargs):
            raise RuntimeError("tail start failed")

        def stop(self):
            self.stopped = True

        def restarts(self):
            return []

    monkeypatch.chdir(tmp_path)          # the session logs under ./logs
    tail = BrokenTail()
    session = experiments.Session(config, "broken", restart=False, peer=tail)
    with pytest.raises(RuntimeError, match="tail start failed"):
        with session:
            pass
    procs = session.cluster.procs
    assert procs and all(p.poll() is not None for p in procs.values())
    assert tail.stopped
