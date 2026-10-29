"""FastOps (CPU) matmul for >3-D inputs: the numba kernel is 3-D only, so batch
dims are broadcast and flattened first (equal batch dims are GPT-2 attention's case)."""
import numpy as np
import pytest

import minitorch
from minitorch.tensor_functions import tensor_from_numpy

BACKEND = minitorch.TensorBackend(minitorch.FastOps)


@pytest.mark.parametrize("sa,sb", [
    ((2, 3, 4, 5), (2, 3, 5, 6)), ((2, 3, 4, 5), (1, 3, 5, 6)), ((2, 1, 4, 5), (2, 3, 5, 6)),
    ((4, 5), (2, 3, 5, 6)), ((2, 3, 4, 5), (5, 6)), ((3, 4, 5), (2, 3, 5, 6)),
])
def test_fast_matmul_broadcast_matches_numpy(sa, sb):
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(sa).astype(np.float32), rng.standard_normal(sb).astype(np.float32)
    out = tensor_from_numpy(a, backend=BACKEND) @ tensor_from_numpy(b, backend=BACKEND)
    np.testing.assert_allclose(out.to_numpy(), a @ b, rtol=1e-4, atol=1e-4)
