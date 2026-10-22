"""Stage 3 benchmark: grammar cost over a stream of requests (no model).

Each request brings a tool set (``static``: the same set every time; ``dynamic``:
a random subset of a larger tool pool), compiles it, then decodes one random
valid tool call (replayed tokens). Engines are reused across requests, so
cross-request caches count. Per request we record:

* ``compile_ms``  - compile_tool_calls()
* ``first_mask_ms`` - compile + first mask = grammar time before the first token can be sampled
* ``total_ms``    - compile + every mask of the call (includes Stage 3 JIT work)

    python scripts/bench_compile.py --n-tools 1 4 16 32 --overlap low high --mode static dynamic \
        --engines cached toolgrammar_eager toolgrammar xgrammar --out results/compile.jsonl
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os
import random
import time

import numpy as np
from transformers import AutoTokenizer

from toolgrammar.grammar import TokenizerInfo, allocate_bitmask, get_engine
from toolgrammar.grammar.tokenizer_info import TOKENIZERS
from toolgrammar.workloads import make_toolset, tool_call_schema
from toolgrammar.workloads.instances import dumps, random_instance
from toolgrammar.workloads.tool_call import normalize_tool


def request_stream(n_tools, overlap, mode, n_requests, pool_size, complexity, seed):
    pool = make_toolset(max(pool_size, n_tools), complexity, overlap, seed=seed)
    rng = random.Random(seed + 1)
    fixed = pool[:n_tools]
    for _ in range(n_requests):
        yield list(fixed) if mode == "static" else rng.sample(pool, n_tools)


def run_request(engine, tok, info, tools, rng):
    t0 = time.perf_counter()
    compiled = engine.compile_tool_calls(tools)
    t1 = time.perf_counter()
    tool = normalize_tool(rng.choice(tools))
    call = {"name": tool["name"], "arguments": random_instance(tool["parameters"], rng)}
    trace = tok.encode(dumps(call), add_special_tokens=False) + [info.stop_token_ids[0]]
    m = engine.matcher(compiled)
    bm = allocate_bitmask(info.vocab_size)
    masks = []
    for t in trace:
        s = time.perf_counter()
        m.fill_next_token_bitmask(bm)
        masks.append(time.perf_counter() - s)
        assert m.accept_token(t)
    return {"compile_ms": (t1 - t0) * 1e3, "first_mask_ms": (t1 - t0 + masks[0]) * 1e3,
            "total_ms": (t1 - t0 + sum(masks)) * 1e3, "steps": len(trace)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="gpt2")
    p.add_argument("--engines", nargs="+", default=["cached", "toolgrammar_eager", "toolgrammar", "xgrammar"])
    p.add_argument("--n-tools", nargs="+", type=int, default=[1, 4, 16, 32])
    p.add_argument("--overlap", nargs="+", default=["low", "high"])
    p.add_argument("--mode", nargs="+", default=["static", "dynamic"])
    p.add_argument("--complexity", nargs="+", default=["nested"])
    p.add_argument("--requests", type=int, default=10)
    p.add_argument("--pool", type=int, default=64, help="tool pool size for dynamic tool sets")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1, help="repeat with seeds seed, seed+1, ...")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(TOKENIZERS.get(args.tokenizer, args.tokenizer))
    info = TokenizerInfo.from_huggingface(tok)
    rows = []
    import itertools
    for rep_i, mode, complexity, overlap, n in itertools.product(range(args.repeats), args.mode, args.complexity,
                                                                 args.overlap, args.n_tools):
                seed = args.seed + rep_i
                for name in args.engines:
                    engine = get_engine(name, info)              # fresh engine: cold start per config
                    rng = random.Random(seed)
                    reqs, snaps = [], []
                    for tools in request_stream(n, overlap, mode, args.requests, args.pool, complexity, seed):
                        reqs.append(run_request(engine, tok, info, tools, rng))
                        st = engine.stats()
                        snaps.append((st.get("store_lookups"), st.get("store_built"), st.get("grammar_cache_hits")))
                    cold, warm = reqs[0], reqs[1:]
                    # store hit rate over warm requests: positions served without classification
                    hit = float("nan")
                    shared = name.startswith("toolgrammar")      # engines with an engine-wide store
                    if shared and snaps[-1][0] is not None and len(snaps) > 1 and snaps[-1][0] > snaps[0][0]:
                        hit = 1 - (snaps[-1][1] - snaps[0][1]) / (snaps[-1][0] - snaps[0][0])
                    agg = lambda k: float(np.mean([r[k] for r in warm])) if warm else float("nan")
                    st = engine.stats()
                    row = {"engine": name, "tokenizer": args.tokenizer, "mode": mode, "overlap": overlap,
                           "complexity": complexity, "rep": rep_i, "seed": seed,
                           "n_tools": n, "requests": len(reqs), "warm_store_hit_rate": hit,
                           "warm_grammar_cache_hit_rate": ((snaps[-1][2] - snaps[0][2]) / (len(snaps) - 1)
                                                           if shared and len(snaps) > 1 else float("nan")),
                           "cold_compile_ms": cold["compile_ms"], "cold_first_mask_ms": cold["first_mask_ms"],
                           "cold_total_ms": cold["total_ms"],
                           "warm_compile_ms": agg("compile_ms"), "warm_first_mask_ms": agg("first_mask_ms"),
                           "warm_total_ms": agg("total_ms"),
                           "store_entries": st.get("store_entries", st.get("cache_positions")),
                           "store_bytes": st.get("store_bytes", st.get("cache_bytes", st.get("cache_size_bytes")))}
                    rows.append(row)
                    print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
