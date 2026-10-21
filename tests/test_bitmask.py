import numpy as np
import pytest

from toolgrammar.grammar.bitmask import (allocate_bitmask, apply_bitmask_inplace, bitmask_from_bool,
                                         bitmask_size, bitmask_to_bool, count_allowed, set_token)


@pytest.mark.parametrize("V", [1, 31, 32, 33, 50257, 128256])
def test_roundtrip(V):
    rng = np.random.default_rng(V)
    allowed = rng.random(V) < 0.3
    bm = bitmask_from_bool(allowed)
    assert bm.shape == (bitmask_size(V),) and bm.dtype == np.int32
    assert np.array_equal(bitmask_to_bool(bm, V), allowed)
    assert count_allowed(bm, V) == allowed.sum()


def test_set_token_and_apply():
    V = 100
    bm = allocate_bitmask(V, fill_all=False)
    for t in (0, 31, 32, 63, 99):
        set_token(bm, t)
    logits = np.zeros(V, dtype=np.float32)
    apply_bitmask_inplace(logits, bm)
    assert set(np.flatnonzero(np.isfinite(logits))) == {0, 31, 32, 63, 99}
    set_token(bm, 31, allowed=False)
    assert not bitmask_to_bool(bm, V)[31]


def test_layout_matches_xgrammar():
    xgr = pytest.importorskip("xgrammar")
    torch = pytest.importorskip("torch")
    V = 1000
    allowed = np.random.default_rng(0).random(V) < 0.5
    logits = torch.zeros(V)
    xgr.apply_token_bitmask_inplace(logits, torch.from_numpy(bitmask_from_bool(allowed)))
    assert np.array_equal(np.isfinite(logits.numpy()), allowed)
