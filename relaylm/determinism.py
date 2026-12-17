"""Settings that make repeated runs on the same GPU produce identical numbers."""

from __future__ import annotations

import logging
import os
import random

log = logging.getLogger(__name__)

CUBLAS_WORKSPACE = ":4096:8"


def enable_determinism(seed: int = 0) -> None:
    """Call before any CUDA work in the process.

    cuBLAS reads CUBLAS_WORKSPACE_CONFIG when it is first used, and deterministic mode
    raises an error on cuBLAS calls without it.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)

    import numpy as np
    import torch

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        log.warning("CUDA was initialised before enable_determinism(); "
                    "CUBLAS_WORKSPACE_CONFIG may be ignored")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # TF32 doesn't exist on Pascal or Turing; turned off so runs on newer GPUs still match.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
