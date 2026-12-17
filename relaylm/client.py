"""Client: submit a prompt and stream tokens back.

    python -m relaylm.client --address localhost:50050 --prompt "The capital of France is"
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from dataclasses import dataclass, field

import grpc

from relaylm.channels import channel
from relaylm.rpc import relaylm_pb2 as pb
from relaylm.rpc import relaylm_pb2_grpc as pb_grpc


@dataclass
class Generation:
    request_id: str = ""
    token_ids: list[int] = field(default_factory=list)
    text: str = ""
    finish_reason: str = ""
    error: str = ""
    submitted_at: float = 0.0
    first_token_at: float | None = None
    finished_at: float | None = None
    resumes: int = 0                   # times the stream dropped and was resumed

    @property
    def ttft_s(self) -> float | None:
        return None if self.first_token_at is None else self.first_token_at - self.submitted_at

    @property
    def latency_s(self) -> float | None:
        return None if self.finished_at is None else self.finished_at - self.submitted_at


def stub_for(address: str) -> pb_grpc.CoordinatorStub:
    return pb_grpc.CoordinatorStub(channel(address))


# A stream that ends with one of these is worth resuming: the coordinator went away
# (crash, restart) or the connection broke.
RESUMABLE = (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.CANCELLED, grpc.StatusCode.UNKNOWN,
             grpc.StatusCode.INTERNAL)


def generate(stub: pb_grpc.CoordinatorStub, prompt: str = "",
             prompt_token_ids: list[int] | None = None, max_new_tokens: int = 0,
             request_id: str = "", timeout: float | None = None, on_token=None,
             resume: bool = False, resume_window_s: float = 120.0) -> Generation:
    """Submit a prompt and collect its tokens. With resume=True a dropped stream is
    opened again with the same request id and resume_from_step, until resume_window_s
    passes without progress; the tokens still arrive exactly once and in order."""
    if resume and not request_id:
        request_id = uuid.uuid4().hex[:12]
    g = Generation(submitted_at=time.perf_counter())
    pieces = []
    deadline = None if timeout is None else time.monotonic() + timeout
    last_progress = time.monotonic()
    while True:
        req = pb.SubmitRequest(client_request_id=request_id, prompt=prompt,
                               prompt_token_ids=prompt_token_ids or [],
                               max_new_tokens=max_new_tokens,
                               resume_from_step=len(g.token_ids))
        left = None if deadline is None else max(0.1, deadline - time.monotonic())
        try:
            for event in stub.Submit(req, timeout=left):
                g.request_id = event.request_id
                if event.step:
                    if g.first_token_at is None:
                        g.first_token_at = time.perf_counter()
                    if event.step != len(g.token_ids) + 1:
                        raise RuntimeError(f"out-of-order token: step {event.step} after "
                                           f"{len(g.token_ids)}")
                    g.token_ids.append(event.token_id)
                    pieces.append(event.text)
                    last_progress = time.monotonic()
                    if on_token:
                        on_token(event)
                if event.finished:
                    g.finish_reason, g.error = event.finish_reason, event.error
                    break
            else:
                raise grpc.RpcError()      # stream ended without a final event
            break
        except grpc.RpcError as e:
            code = e.code() if hasattr(e, "code") else grpc.StatusCode.UNAVAILABLE
            if not resume or code not in RESUMABLE \
                    or time.monotonic() - last_progress > resume_window_s \
                    or (deadline is not None and time.monotonic() > deadline):
                raise
            g.resumes += 1
            time.sleep(0.2)
    g.finished_at = time.perf_counter()
    g.text = "".join(pieces)
    return g


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--address", default="localhost:50050")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=0)
    args = parser.parse_args()

    print(args.prompt, end="", flush=True)
    g = generate(stub_for(args.address), args.prompt, max_new_tokens=args.max_new_tokens,
                 on_token=lambda e: print(e.text, end="", flush=True))
    print(f"\n\n[{len(g.token_ids)} tokens, finish={g.finish_reason}"
          f"{', error=' + g.error if g.error else ''}, "
          f"first token {g.ttft_s * 1000:.0f} ms, total {g.latency_s:.2f} s]"
          if g.ttft_s is not None else f"\n[no tokens: {g.finish_reason} {g.error}]")
    return 0 if g.finish_reason in ("eos", "length") else 1


if __name__ == "__main__":
    sys.exit(main())
