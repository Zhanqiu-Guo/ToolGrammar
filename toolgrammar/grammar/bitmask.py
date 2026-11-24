"""Packed token bitmasks, layout-compatible with XGrammar.

A bitmask for a vocabulary of size V is an ``int32`` array of shape
``(ceil(V / 32),)`` (or ``(batch, ceil(V / 32))``); token ``i`` is allowed iff
bit ``i % 32`` of word ``i // 32`` is set. Sharing XGrammar's layout lets us
diff our masks against the official implementation bit-for-bit.
"""
from __future__ import annotations

import numpy as np

BITS = 32


def bitmask_size(vocab_size: int) -> int:
    return (vocab_size + BITS - 1) // BITS


def allocate_bitmask(vocab_size: int, batch: int | None = None, fill_all: bool = True) -> np.ndarray:
    shape = (bitmask_size(vocab_size),) if batch is None else (batch, bitmask_size(vocab_size))
    return np.full(shape, -1 if fill_all else 0, dtype=np.int32)


def bitmask_from_bool(allowed: np.ndarray) -> np.ndarray:
    """bool[V] -> int32[ceil(V/32)]"""
    allowed = np.asarray(allowed, dtype=bool)
    pad = (-allowed.shape[-1]) % BITS
    if pad:
        allowed = np.concatenate([allowed, np.zeros(allowed.shape[:-1] + (pad,), dtype=bool)], axis=-1)
    packed = np.packbits(allowed.reshape(*allowed.shape[:-1], -1, BITS), axis=-1, bitorder="little")
    return packed.view(np.uint32).view(np.int32).reshape(*allowed.shape[:-1], -1)


def bitmask_to_bool(bitmask: np.ndarray, vocab_size: int) -> np.ndarray:
    """int32[..., ceil(V/32)] -> bool[..., V]"""
    bits = np.unpackbits(np.ascontiguousarray(bitmask).view(np.uint8), axis=-1, bitorder="little")
    return bits[..., :vocab_size].astype(bool)


def set_token(bitmask: np.ndarray, token_id: int, allowed: bool = True) -> None:
    word, bit = divmod(token_id, BITS)
    m = np.int32(np.uint32(1 << bit).view(np.int32))
    if allowed:
        bitmask[..., word] |= m
    else:
        bitmask[..., word] &= ~m


def _core():
    """The C++ core, or None when it is not built (``./compile_core.sh``)."""
    try:
        from toolgrammar import _core as core
    except ImportError:
        return None
    return core


def _fast_path(logits: np.ndarray, bitmask: np.ndarray) -> bool:
    return (logits.ndim == 1 and bitmask.ndim == 1 and logits.dtype in (np.float32, np.float64)
            and bitmask.dtype == np.int32 and logits.flags.c_contiguous and bitmask.flags.c_contiguous
            and logits.flags.writeable)


def apply_bitmask_numpy(logits: np.ndarray, bitmask: np.ndarray) -> np.ndarray:
    """Reference implementation: unpack the bits to a bool array, then index."""
    allowed = bitmask_to_bool(bitmask, logits.shape[-1])
    logits[~allowed] = -np.inf
    return logits


def apply_bitmask_inplace(logits: np.ndarray, bitmask: np.ndarray, backend: str = "auto") -> np.ndarray:
    """Set logits of disallowed tokens to -inf. logits: (V,) or (B, V).

    ``backend``: ``"numpy"`` (reference), ``"cpp"`` (word-level loop in the C++ core), or
    ``"auto"`` (C++ when the core is built and the arrays qualify, else NumPy).
    """
    if backend != "numpy":
        core = _core()
        if core is not None and _fast_path(logits, bitmask):
            core.apply_bitmask(logits, bitmask)
            return logits
        if backend == "cpp":
            raise ValueError("C++ apply needs the built core and 1-D contiguous float32/float64 logits")
    return apply_bitmask_numpy(logits, bitmask)


def masked_argmax(logits: np.ndarray, bitmask: np.ndarray, backend: str = "auto") -> int:
    """Greedy token under the mask: argmax over allowed tokens, lowest id on ties.

    The C++ path reads only the logits of allowed tokens and writes nothing; the NumPy path
    masks a copy. Returns -1 if no token is allowed.
    """
    if backend != "numpy":
        core = _core()
        if core is not None and _fast_path(logits, bitmask):
            return int(core.masked_argmax(logits, bitmask))
        if backend == "cpp":
            raise ValueError("C++ masked argmax needs the built core and 1-D contiguous float32/float64 logits")
    allowed = bitmask_to_bool(bitmask, logits.shape[-1])
    if not allowed.any():
        return -1
    return int(np.argmax(np.where(allowed, logits, -np.inf)))


def count_allowed(bitmask: np.ndarray, vocab_size: int) -> int:
    return int(bitmask_to_bool(bitmask, vocab_size).sum())
