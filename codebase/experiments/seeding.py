import os
import random

import numpy as np

DEFAULT_SEED = 0


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed every random number generator we use and force deterministic GPU kernels.

    Must be called before the first CUDA operation, because cuBLAS reads
    CUBLAS_WORKSPACE_CONFIG when it is initialised.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
