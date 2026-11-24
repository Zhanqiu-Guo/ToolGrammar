"""Where grammar compile time goes (C++ Stage 3 engine).

Replays a request stream and splits the grammar time of each request into phases: the Python
schema compiler, rule sync to the C++ store, FIRST/FOLLOW, classification at compile time, and
per-tool JIT classification inside the first masks. Also prints the work counters of the
classifier (positions, trie nodes, parser steps) so the cost per unit of work is visible.

    python scripts/profile_compile.py --n-tools 32 --mode dynamic --engines toolgrammar_cpp toolgrammar_cpp_eager
"""
import _bootstrap
import argparse
import json
import os
import random

from transformers import AutoTokenizer

from bench_compile import request_stream, run_request
from toolgrammar.eval.sysinfo import load_snapshot, system_info
from toolgrammar.grammar import TokenizerInfo, get_engine
from toolgrammar.grammar.tokenizer_info import TOKENIZERS

PHASES = ("schema_ms", "sync_ms", "follow_ms", "classify_ms")
COUNTERS = ("classified", "classify_nodes", "classify_steps", "classify_memo_hits", "store_built", "store_lookups",
            "frames", "states")


def profile_stream(name, tok, info, tokenizer, args, seed):
    _bootstrap.settle_gc()
    engine = get_engine(name, info)
    start = dict(engine.stats())              # work done at construction (prewarm) is not a request's
    rng = random.Random(seed)
    reqs, snaps = [], []
    for tools in request_stream(args.n_tools, args.overlap, args.mode, args.requests, max(args.pool, 2 * args.n_tools),
                                args.complexity, seed, args.workload):
        reqs.append(run_request(engine, tok, info, tools, rng))
        snaps.append(dict(engine.stats()))

    def span(lo, hi):                         # requests lo..hi-1 (first request = cold)
        after, before = snaps[hi - 1], (snaps[lo - 1] if lo else start)
        n = hi - lo
        d = lambda k: (after.get(k, 0) or 0) - (before.get(k, 0) or 0)
        phases = {p: d("profile_" + p) / n for p in PHASES}
        counters = {c: d(c) / n for c in COUNTERS}
        compile_ms = sum(r["compile_ms"] for r in reqs[lo:hi]) / n
        total_ms = sum(r["total_ms"] for r in reqs[lo:hi]) / n
        build_ms = d("store_build_ms") / n     # all classification, at compile time and inside masks (JIT)
        out = {"compile_ms": compile_ms, "total_ms": total_ms, "mask_ms": total_ms - compile_ms,
               # lazy_ms: argument grammars built on first use (Python schema compiler + view refresh), inside masks
               "lazy_ms": d("profile_lazy_ms") / n, "lazy_built": d("lazy_built") / n,
               "classify_all_ms": build_ms, "jit_classify_ms": max(build_ms - phases["classify_ms"], 0.0),
               "python_other_ms": compile_ms - sum(phases.values()), **phases, **counters}
        c = counters
        if c["classified"]:
            out.update({"us_per_position": 1e3 * build_ms / c["classified"],
                        "nodes_per_position": c["classify_nodes"] / c["classified"],
                        "steps_per_position": c["classify_steps"] / c["classified"],
                        "ns_per_node": 1e6 * build_ms / max(c["classify_nodes"], 1),
                        "memo_hit_rate": c["classify_memo_hits"] / max(c["classify_memo_hits"] + c["classify_steps"], 1)})
        return out

    row = {"engine": name, "tokenizer": tokenizer, "workload": args.workload, "mode": args.mode,
           "n_tools": args.n_tools, "overlap": args.overlap, "complexity": args.complexity, "seed": seed,
           "requests": len(reqs), "cold": span(0, 1)}
    if len(reqs) > 1:
        row["warm"] = span(1, len(reqs))
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="gpt2")
    p.add_argument("--engines", nargs="+", default=["toolgrammar_cpp", "toolgrammar_cpp_eager"],
                   help="C++ Stage 3 engine specs (the per-phase profile lives in CppToolGrammarEngine)")
    p.add_argument("--workload", default="synthetic")
    p.add_argument("--n-tools", type=int, default=32)
    p.add_argument("--overlap", default="medium")
    p.add_argument("--complexity", default="nested")
    p.add_argument("--mode", default="dynamic")
    p.add_argument("--requests", type=int, default=10)
    p.add_argument("--pool", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(TOKENIZERS.get(args.tokenizer, args.tokenizer))
    info = TokenizerInfo.from_huggingface(tok)
    env = system_info()
    out = None
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        out = open(args.out, "a")
    for rep in range(args.repeats):
        for name in args.engines:
            row = profile_stream(name, tok, info, args.tokenizer, args, args.seed + rep)
            row.update({"rep": rep, "commit": env["commit"], **load_snapshot()})
            for part in ("cold", "warm"):
                if part not in row:
                    continue
                r = row[part]
                print(f"{name:26s} {part:4s} total {r['total_ms']:7.2f} ms = compile {r['compile_ms']:7.2f} "
                      f"(schema {r['schema_ms']:.2f} + sync {r['sync_ms']:.2f} + follow {r['follow_ms']:.2f} + "
                      f"classify {r['classify_ms']:.2f} + other {r['python_other_ms']:.2f}) + masks {r['mask_ms']:.2f} "
                      f"(JIT classify {r['jit_classify_ms']:.2f}, lazy build {r['lazy_ms']:.2f} for {r['lazy_built']:.1f} tools)")
                if "us_per_position" in r:
                    print(f"{'':31s} classifier: {r['classified']:.0f} positions, {r['us_per_position']:.1f} us each, "
                          f"{r['nodes_per_position']:.0f} trie nodes and {r['steps_per_position']:.0f} parser steps "
                          f"per position, {r['ns_per_node']:.0f} ns per node, memo hit rate {r['memo_hit_rate']:.2f}")
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()
    if out:
        out.close()


if __name__ == "__main__":
    main()
