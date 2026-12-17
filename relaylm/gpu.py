"""GPU helpers that don't need a GPU to test."""

from __future__ import annotations

import re
import shutil
import subprocess


def device_tag_from_name(name: str) -> str:
    """'NVIDIA GeForce RTX 2080 Ti' -> 'rtx-2080-ti'; used to name golden files."""
    name = re.sub(r"^nvidia\s+(geforce\s+)?", "", name.lower())
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-") or "cpu"


def first_gpu_name() -> str | None:
    """Name of the first visible GPU without starting CUDA in this process."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    names = [line.strip() for line in out.splitlines() if line.strip()]
    return names[0] if names else None


def arch_supported(major: int, minor: int, arch_list: list[str]) -> bool:
    """Can a PyTorch build with these compiled architectures run on an sm_<major><minor> GPU?

    Compiled code (sm_XY) runs on any GPU with the same major version and an equal or
    higher minor version, so sm_60 code runs on a GTX 1080 Ti (sm_61). PTX (compute_XY)
    is compiled at load time for any GPU at or above XY.
    """
    for arch in arch_list:
        kind, _, digits = arch.partition("_")
        if not digits.isdigit():
            continue
        a_major, a_minor = int(digits[:-1]), int(digits[-1])
        if kind == "sm" and a_major == major and a_minor <= minor:
            return True
        if kind == "compute" and (a_major, a_minor) <= (major, minor):
            return True
    return False
