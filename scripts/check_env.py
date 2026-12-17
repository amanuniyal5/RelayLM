"""Check that this machine can run RelayLM, and fingerprint its fp32 arithmetic.

    python scripts/check_env.py [--out results/env]

Checks: PyTorch and CUDA versions, every visible GPU is supported by this PyTorch build,
deterministic mode is on, repeated GPU computations match bit for bit, and the
gRPC/transformers imports work. Writes a JSON report named after the host and GPU.

The fingerprint is a hash of a fixed fp32 computation (matmul, softmax, RMSNorm). The same
GPU model should always give the same hash; different GPU models usually won't, which is
correction 1 in docs/PLAN.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relaylm.determinism import enable_determinism  # noqa: E402
from relaylm.gpu import arch_supported  # noqa: E402


def fixed_computation(torch, device):
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(64, 1536, generator=g).to(device)
    w = torch.randn(1536, 1536, generator=g).to(device) / 40
    h = x @ w
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)   # RMSNorm
    attn = torch.softmax(h @ h.T / 39.2, dim=-1) @ h                # attention-shaped op
    return attn.cpu().contiguous()


def fingerprint(t) -> str:
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="results/env")
    args = parser.parse_args()

    enable_determinism(0)
    import torch

    report = {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
        "devices": [],
        "checks": {},
    }
    checks = report["checks"]
    checks["deterministic_mode"] = torch.are_deterministic_algorithms_enabled()

    for mod in ("grpc", "google.protobuf", "transformers", "numpy"):
        try:
            m = __import__(mod, fromlist=["__version__"])
            report[mod] = getattr(m, "__version__", "ok")
            checks[f"import_{mod}"] = True
        except ImportError:
            checks[f"import_{mod}"] = False

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
    checks["cuda_available"] = torch.cuda.is_available()

    for dev in devices:
        info = {"device": str(dev)}
        if dev.type == "cuda":
            props = torch.cuda.get_device_properties(dev)
            info.update(name=props.name, capability=f"sm_{props.major}{props.minor}",
                        memory_gb=round(props.total_memory / 2**30, 1),
                        supported_by_build=arch_supported(props.major, props.minor,
                                                          report["arch_list"]))
            checks[f"{dev}_supported"] = info["supported_by_build"]
        else:
            info["name"] = platform.processor() or "cpu"
        a = fixed_computation(torch, dev)
        b = fixed_computation(torch, dev)
        info["repeatable"] = torch.equal(a, b)
        info["fingerprint"] = fingerprint(a)
        checks[f"{dev}_repeatable"] = info["repeatable"]
        report["devices"].append(info)

    # On a CPU-only machine CUDA is expected to be missing; don't fail for that.
    required = {k: v for k, v in checks.items()
                if not (k == "cuda_available" and devices[0].type == "cpu")}
    ok = all(required.values())
    report["ok"] = ok

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu = report["devices"][0].get("name", "cpu").lower()
    slug = "".join(c if c.isalnum() else "-" for c in gpu).strip("-")
    path = out_dir / f"{report['host'].split('.')[0]}_{slug}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"torch {report['torch']} (CUDA {report['torch_cuda']}), python {report['python']}")
    for d in report["devices"]:
        extra = f" {d.get('capability', '')} {d.get('memory_gb', '')} GB" if "capability" in d else ""
        print(f"  {d['device']}: {d['name']}{extra}  repeatable={d['repeatable']}  "
              f"fingerprint={d['fingerprint']}")
    for name, passed in checks.items():
        print(f"  [{'ok' if passed else 'FAIL'}] {name}")
    print(f"report: {path}")
    print("ENV CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
