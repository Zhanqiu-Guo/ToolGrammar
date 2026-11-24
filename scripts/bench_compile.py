"""Stage 3 benchmark: grammar cost over a stream of requests (no model).

Each request brings a tool set, compiles it, then decodes one random valid tool call (replayed
tokens). Engines are reused across requests, so cross-request caches count. Tool sets per mode:

* ``static``   - the same ``n`` tools in every request;
* ``dynamic``  - ``n`` tools sampled from a pool, so tools recur across requests;
* ``disjoint`` - ``n`` tools no earlier request has seen, so only fragments shared between
                 *different* tools (and generic JSON fragments) can be reused;
* ``native``   - BFCL only: each request uses the tool list of one BFCL example.

Workloads: ``synthetic`` tool sets (``--complexity``, ``--overlap``) or the distinct tools of BFCL
categories (``bfcl:multiple``, ``bfcl:live_multiple+multiple``, ...).

Per request we record:

* ``compile_ms``    - compile_tool_calls()
* ``first_mask_ms`` - compile + first mask = grammar time before the first token can be sampled
* ``total_ms``      - compile + every mask of the call (includes Stage 3 JIT work)

    python scripts/bench_compile.py --n-tools 1 4 16 32 --overlap low high --mode static dynamic \\
        --engines cached_cpp toolgrammar_cpp xgrammar xgrammar@max_threads=1 --out results/compile.jsonl
"""
import _bootstrap
import argparse
import itertools
import json
import os
import random
import time

import numpy as np
from transformers import AutoTokenizer

from toolgrammar.eval.replay import replay
from toolgrammar.eval.sysinfo import load_snapshot, system_info
import toolgrammar.grammar as _grammar
from toolgrammar.grammar import TokenizerInfo, allocate_bitmask, get_engine
from toolgrammar.grammar.tokenizer_info import TOKENIZERS
from toolgrammar.workloads import load_bfcl, make_toolset
from toolgrammar.workloads.instances import dumps, random_instance
from toolgrammar.workloads.tool_call import normalize_tool

try:
    from toolgrammar.workloads.tool_call import normalize_tools
except ImportError:      # checkouts before the final evaluation (TOOLGRAMMAR_ROOT): they normalize
    def normalize_tools(tools):          # inside the engine on every request, as they always did
        return tools


EXTERNAL_ENGINES = getattr(_grammar, "EXTERNAL_ENGINES", frozenset())     # absent in older checkouts


def bfcl_examples(categories):
    """Tool lists of BFCL examples, in dataset order, for ``categories`` joined with ``+``."""
    return [ex["function"] for cat in categories.split("+") for ex in load_bfcl(cat)]


def bfcl_pool(categories):
    """Distinct BFCL tools (first definition of each name), in dataset order."""
    seen, pool = set(), []
    for tools in bfcl_examples(categories):
        for tool in tools:
            if tool["name"] not in seen:
                seen.add(tool["name"])
                pool.append(tool)
    return pool


def request_stream(n_tools, overlap, mode, n_requests, pool_size, complexity, seed, workload="synthetic"):
    """Yield the tool list of each request."""
    rng = random.Random(seed + 1)
    if mode == "native":
        assert workload.startswith("bfcl:"), "native mode needs a bfcl workload"
        examples = bfcl_examples(workload.split(":", 1)[1])
        random.Random(seed).shuffle(examples)
        for tools in examples[:n_requests]:
            yield normalize_tools(tools)
        return
    need = n_tools * n_requests if mode == "disjoint" else max(pool_size, n_tools)
    if workload == "synthetic":
        pool = make_toolset(need, complexity, overlap, seed=seed)
    else:
        pool = bfcl_pool(workload.split(":", 1)[1])
        random.Random(seed).shuffle(pool)
        assert len(pool) >= need, f"{workload} has {len(pool)} distinct tools, {mode} needs {need}"
        pool = pool[:need]
    # tools reach every engine in standard JSON Schema, converted once and outside the timed region
    pool = normalize_tools(pool)
    for i in range(n_requests):
        if mode == "static":
            yield pool[:n_tools]
        elif mode == "dynamic":
            yield rng.sample(pool, n_tools)
        elif mode == "disjoint":
            yield pool[i * n_tools:(i + 1) * n_tools]
        else:
            raise ValueError(mode)


def run_request(engine, tok, info, tools, rng, ref=None):
    """Compile ``tools`` and decode one random valid call. With ``ref`` (a reference engine), the
    trace is then replayed once more, untimed, and every mask is compared with the reference."""
    t0 = time.perf_counter()
    compiled = engine.compile_tool_calls(tools)
    t1 = time.perf_counter()
    tool = normalize_tool(rng.choice(tools))
    call = {"name": tool["name"], "arguments": random_instance(tool["parameters"], rng)}
    trace = tok.encode(dumps(call), add_special_tokens=False) + [info.stop_token_ids[0]]
    m = engine.matcher(compiled)
    bm = allocate_bitmask(info.vocab_size)
    masks, rejected = [], 0
    for t in trace:
        s = time.perf_counter()
        m.fill_next_token_bitmask(bm)
        masks.append(time.perf_counter() - s)
        if not m.accept_token(t):
            # Our engines and XGrammar must accept every valid call. The other engines generate
            # their own JSON language and may refuse one; the request then ends here and is counted.
            assert engine.name in EXTERNAL_ENGINES, f"{engine.name} rejected a valid call"
            rejected = 1
            break
    checked = 0
    if ref is not None:
        replay(engine, compiled, trace, ref, ref.compile_tool_calls(tools))      # raises on any differing mask
        checked = len(trace)
    return {"compile_ms": (t1 - t0) * 1e3, "first_mask_ms": (t1 - t0 + masks[0]) * 1e3,
            "total_ms": (t1 - t0 + sum(masks)) * 1e3, "steps": len(trace),
            # the engine's own compile timer: for XGrammar it leaves out our schema normalization
            "engine_compile_ms": compiled.compile_s * 1e3,
            "max_mask_ms": max(masks) * 1e3, "n_tools": len(tools), "checked_steps": checked, "rejected": rejected}


def run_stream(name, tok, info, tokenizer, stream_args, n_requests, ref=None):
    """One fresh engine (cold start) over one request stream -> result row."""
    n, overlap, mode, complexity, seed, pool, workload = stream_args
    _bootstrap.settle_gc()
    before = load_snapshot()
    engine = get_engine(name, info)
    rng = random.Random(seed)
    reqs, snaps = [], []
    for tools in request_stream(n, overlap, mode, n_requests, pool, complexity, seed, workload):
        reqs.append(run_request(engine, tok, info, tools, rng, ref))
        st = engine.stats()
        snaps.append((st.get("store_lookups"), st.get("store_built"), st.get("grammar_cache_hits"),
                      st.get("memory_bytes", st.get("cache_size_bytes"))))
    cold, warm = reqs[0], reqs[1:]
    shared = name.startswith("toolgrammar")      # engines with an engine-wide store
    # store hit rate over warm requests: positions served without classification
    hit = float("nan")
    if shared and snaps[-1][0] is not None and len(snaps) > 1 and snaps[-1][0] > snaps[0][0]:
        hit = 1 - (snaps[-1][1] - snaps[0][1]) / (snaps[-1][0] - snaps[0][0])
    agg = lambda k: float(np.mean([r[k] for r in warm])) if warm else float("nan")
    med = lambda k: float(np.median([r[k] for r in warm])) if warm else float("nan")
    st = engine.stats()
    row = {"engine": name, "tokenizer": tokenizer, "workload": workload, "mode": mode, "overlap": overlap,
           "complexity": complexity, "seed": seed, "pool": pool,
           "n_tools": n if mode != "native" else float(np.mean([r["n_tools"] for r in reqs])),
           "requests": len(reqs), "warm_store_hit_rate": hit,
           "warm_grammar_cache_hit_rate": ((snaps[-1][2] - snaps[0][2]) / (len(snaps) - 1)
                                           if shared and len(snaps) > 1 else float("nan")),
           "cold_compile_ms": cold["compile_ms"], "cold_first_mask_ms": cold["first_mask_ms"],
           "cold_total_ms": cold["total_ms"], "cold_engine_compile_ms": cold["engine_compile_ms"],
           "warm_engine_compile_ms": agg("engine_compile_ms"),
           "checked_steps": sum(r["checked_steps"] for r in reqs),
           "rejected_requests": sum(r["rejected"] for r in reqs),
           "warm_compile_ms": agg("compile_ms"), "warm_first_mask_ms": agg("first_mask_ms"),
           "warm_total_ms": agg("total_ms"), "warm_first_mask_ms_median": med("first_mask_ms"),
           "warm_total_ms_median": med("total_ms"), "warm_max_mask_ms": agg("max_mask_ms"),
           "store_entries": st.get("store_entries", st.get("cache_positions")),
           "store_bytes": st.get("store_bytes", st.get("cache_bytes", st.get("cache_size_bytes"))),
           "memory_bytes": st.get("memory_bytes"),
           # per-request series (request order), for curves over the stream
           "req_first_mask_ms": [round(r["first_mask_ms"], 3) for r in reqs],
           "req_total_ms": [round(r["total_ms"], 3) for r in reqs],
           "req_store_lookups": [s[0] for s in snaps] if shared else None,
           "req_store_built": [s[1] for s in snaps] if shared else None,
           # self-reported cache size after each request (ours: estimated heap of store and views;
           # XGrammar: get_cache_size_bytes()); bench_memory.py measures both on one basis
           "req_memory_bytes": [s[3] for s in snaps],
           "req_n_tools": [r["n_tools"] for r in reqs],
           "load1": before["load1"], "calib_ms": before["calib_ms"]}
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="gpt2")
    p.add_argument("--engines", nargs="+", default=["cached", "toolgrammar_eager", "toolgrammar", "xgrammar"],
                   help="engine specs, e.g. toolgrammar_cpp xgrammar@max_threads=1")
    p.add_argument("--workload", default="synthetic", help="synthetic | bfcl:<category>[+<category>...]")
    p.add_argument("--n-tools", nargs="+", type=int, default=[1, 4, 16, 32])
    p.add_argument("--overlap", nargs="+", default=["low", "high"])
    p.add_argument("--mode", nargs="+", default=["static", "dynamic"],
                   choices=["static", "dynamic", "disjoint", "native"])
    p.add_argument("--complexity", nargs="+", default=["nested"])
    p.add_argument("--requests", type=int, default=10)
    p.add_argument("--pool", type=int, default=64,
                   help="tool pool size for dynamic tool sets (at least twice --n-tools is used)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1, help="repeat with seeds seed, seed+1, ...")
    p.add_argument("--check-against", default=None,
                   help="reference engine: after timing a request, replay it and compare every mask bit for bit")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(TOKENIZERS.get(args.tokenizer, args.tokenizer))
    info = TokenizerInfo.from_huggingface(tok)
    ref = get_engine(args.check_against, info) if args.check_against else None
    env = system_info()
    print(json.dumps({"env": env}), flush=True)
    synthetic = args.workload == "synthetic"
    grid = itertools.product(range(args.repeats), args.mode, args.complexity if synthetic else ["-"],
                             args.overlap if synthetic else ["-"], args.n_tools)
    out = None
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        out = open(args.out, "a")
    seen_native = set()
    for rep_i, mode, complexity, overlap, n in grid:
        if mode == "native":                 # tool-set size comes from the data: run once per repeat
            if rep_i in seen_native:
                continue
            seen_native.add(rep_i)
        seed = args.seed + rep_i
        pool = max(args.pool, 2 * n)
        for name in args.engines:
            row = run_stream(name, tok, info, args.tokenizer, (n, overlap, mode, complexity, seed, pool, args.workload),
                             args.requests, ref)
            row.update({"rep": rep_i, "commit": env["commit"], "xgrammar_version": env["xgrammar"]})
            short = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()
                     if not k.startswith("req_")}
            print(json.dumps(short), flush=True)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()
    if out:
        out.close()


if __name__ == "__main__":
    main()
