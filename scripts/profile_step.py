"""Profile one MiniTorch GPT-2 decode step (cProfile) and time key layers.

    python scripts/profile_step.py --device cuda
"""
import _bootstrap  # noqa: F401
import argparse
import cProfile
import pstats
import time

import numpy as np

from toolgrammar.model import load_gpt2
from toolgrammar.model.gpt2 import _t


def timeit(fn, n=3):
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-fused", action="store_true")
    p.add_argument("--context", type=int, default=200)
    args = p.parse_args()

    m = load_gpt2("gpt2", args.device, use_fused_kernel=not args.no_fused and args.device == "cuda")
    cache = m.new_cache()
    m(np.arange(args.context), cache)
    tok = np.array([5])
    for _ in range(2):
        m(tok, cache)

    pr = cProfile.Profile()
    pr.enable()
    step = timeit(lambda: m(tok, cache))
    pr.disable()
    print(f"decode step: {step * 1e3:.1f} ms")
    pstats.Stats(pr).sort_stats("tottime").print_stats(15)

    h = _t(np.random.randn(1, m.cfg.n_embd).astype(np.float32), m.backend)
    print(f"lm_head (768x50257): {timeit(lambda: m.lm_head(h)) * 1e3:.1f} ms")
    print(f"fc_in   (768x3072):  {timeit(lambda: m.blocks[0].fc_in(h)) * 1e3:.1f} ms")
    print(f"q_proj  (768x768):   {timeit(lambda: m.blocks[0].q_proj(h)) * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
