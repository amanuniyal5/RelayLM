"""Shared gRPC settings: messages far over gRPC's 4 MB default must get through.

A micro-batch of long prompts, or one request's KV checkpoint, is tens of megabytes
(4096 tokens x 1536 hidden x 4 bytes = 25 MB for Qwen2.5-1.5B). With the default limit
the receiver refused it with RESOURCE_EXHAUSTED on every retry.
"""

from concurrent import futures

import grpc

from relaylm import config as cfg
from relaylm.channels import SERVER_OPTIONS, channel
from relaylm.proxy import Proxy
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc
from tests.conftest import free_port

BIG = 6 * 1024 * 1024


class Sink(pb_grpc.StageServicer):
    def __init__(self):
        self.received = []

    def Forward(self, request, context):
        self.received.append(len(request.hidden.data))
        return pb.Ack(accepted=True)


def serve(servicer):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=SERVER_OPTIONS)
    pb_grpc.add_StageServicer_to_server(servicer, server)
    port = server.add_insecure_port("localhost:0")
    server.start()
    return server, port


def big_batch() -> pb.ForwardBatch:
    return pb.ForwardBatch(epoch=1, batch_id=1,
                           hidden=pb.Tensor(dtype="float32", shape=[BIG // 4], data=bytes(BIG)))


def test_large_message_reaches_the_server():
    sink = Sink()
    server, port = serve(sink)
    try:
        with channel(f"localhost:{port}") as ch:
            assert pb_grpc.StageStub(ch).Forward(big_batch(), timeout=10).accepted
        assert sink.received == [BIG]
    finally:
        server.stop(0)


def test_large_message_passes_the_proxy():
    sink = Sink()
    server, port = serve(sink)
    proxy = Proxy("stage1", free_port(), f"localhost:{port}",
                  cfg.ProxyConfig(targets=("stage1",)))
    proxy.start()
    try:
        with channel(f"localhost:{proxy.listen_port}") as ch:
            assert pb_grpc.StageStub(ch).Forward(big_batch(), timeout=10).accepted
        assert sink.received == [BIG]
    finally:
        proxy.stop()
        server.stop(0)
