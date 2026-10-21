import os
import sys

# Cap thread pools: torch + numba each default to all cores and thrash each other.
_THREADS = str(max(1, min(4, len(os.sched_getaffinity(0)) // 2)))
for _var in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)

import pytest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def cuda_ready() -> bool:
    try:
        import torch
    except ImportError:
        return False
    kernels = os.path.join(ROOT, "minitorch", "cuda_kernels")
    return torch.cuda.is_available() and all(
        os.path.exists(os.path.join(kernels, f)) for f in ("combine.so", "softmax_kernel.so", "layernorm_kernel.so"))


def pytest_collection_modifyitems(config, items):
    if cuda_ready():
        return
    skip = pytest.mark.skip(reason="needs CUDA GPU + ./compile_cuda.sh")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


def pytest_configure(config):
    try:
        import torch

        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    except ImportError:
        pass
