"""gRPC settings shared by every RelayLM process."""

from __future__ import annotations

import grpc

# No size limit on messages. gRPC refuses to receive anything over 4 MB by default, and
# one micro-batch of prompts is up to max_batch_tokens x hidden size x 4 bytes (25 MB for
# 4096 tokens of Qwen2.5-1.5B), as is a request's KV checkpoint for a long prompt. A
# refused message can never succeed, so the pipeline would retry and recover in a loop.
MESSAGE_LIMITS = [
    ("grpc.max_receive_message_length", -1),
    ("grpc.max_send_message_length", -1),
]

# Reconnect quickly after a peer restarts. By default gRPC waits up to 2 minutes between
# reconnect attempts, and calls made while it waits fail at once with UNAVAILABLE, even
# after the peer is back. Recovery has to reach a restarted worker within a second.
#
# Each channel also gets its own connections. By default channels to the same address in
# one process share them, so a new channel would inherit an old one's reconnect backoff;
# callers open a fresh channel exactly to get rid of that.
CHANNEL_OPTIONS = [
    ("grpc.initial_reconnect_backoff_ms", 100),
    ("grpc.min_reconnect_backoff_ms", 100),
    ("grpc.max_reconnect_backoff_ms", 1000),
    ("grpc.use_local_subchannel_pool", 1),
    *MESSAGE_LIMITS,
]

# Never let two processes share a port (gRPC enables SO_REUSEPORT by default): a restarted
# worker must not bind next to a paused zombie that still holds the port.
SERVER_OPTIONS = [("grpc.so_reuseport", 0), *MESSAGE_LIMITS]


def channel(address: str) -> grpc.Channel:
    return grpc.insecure_channel(address, options=CHANNEL_OPTIONS)
