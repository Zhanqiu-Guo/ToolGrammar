"""Memory of every engine on one basis: anonymous resident memory of a fresh process.

Engines report their own cache sizes in different units (our store counts token-id lists,
XGrammar counts its compiler cache), so those numbers cannot be compared. Here each
(engine, stream) runs in its own process and we read ``RssAnon`` from ``/proc/self/status``
(heap and anonymous mappings, after ``gc.collect()`` and ``malloc_trim``) at three points:

* after the tokenizer and all imports are loaded          -> baseline
* after the engine is constructed                         -> ``engine_mb``  (vocabulary trie, tokenizer tables);
                                                             ``engine_init_ms`` is the construction time
* after the request stream, holding only the engine       -> ``stream_mb``  (compiled grammars and caches kept)

The engine's self-reported numbers are recorded next to them.

    python scripts/bench_memory.py --engines cached_cpp toolgrammar_cpp xgrammar@max_threads=1 \\
        --n-tools 4 32 --mode static dynamic --out results/memory.jsonl
"""
import _bootstrap  # noqa: F401
import argparse
import ctypes
import gc
import itertools
import json
import os
import random
import subprocess
import sys
import time


def rss_anon_mb() -> float:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("RssAnon not found in /proc/self/status")


def child(cfg):
    from transformers import AutoTokenizer

    from bench_compile import request_stream, run_request
    from toolgrammar.grammar import TokenizerInfo, get_engine
    from toolgrammar.grammar.tokenizer_info import TOKENIZERS

    tok = AutoTokenizer.from_pretrained(TOKENIZERS.get(cfg["tokenizer"], cfg["tokenizer"]))
    info = TokenizerInfo.from_huggingface(tok)
    # import everything the engines need before the baseline, so imports are not charged to an engine
    import numpy  # noqa: F401
    import torch  # noqa: F401
    import xgrammar  # noqa: F401

    from toolgrammar.grammar import cpp, dispatch, xgrammar_backend  # noqa: F401

    # The tool lists of the whole stream exist before the baseline and stay alive until the last
    # reading, so the workload's own objects (the parsed BFCL file is larger than any engine's
    # caches) are neither counted nor freed in between, where they would fragment the heap.
    stream = list(request_stream(cfg["n_tools"], cfg["overlap"], cfg["mode"], cfg["requests"], cfg["pool"],
                                 cfg["complexity"], cfg["seed"], cfg["workload"]))
    base = rss_anon_mb()
    t0 = time.perf_counter()
    engine = get_engine(cfg["engine"], info)
    init_ms = (time.perf_counter() - t0) * 1e3      # fresh process: vocabulary structures are built here
    after_engine = rss_anon_mb()
    rng = random.Random(cfg["seed"])
    for tools in stream:
        run_request(engine, tok, info, tools, rng)
    after_stream = rss_anon_mb()
    st = engine.stats()
    row = dict(cfg, engine_init_ms=init_ms, engine_mb=after_engine - base, stream_mb=after_stream - after_engine,
               total_mb=after_stream - base,
               reported_store_bytes=st.get("store_bytes", st.get("cache_bytes")),
               reported_memory_bytes=st.get("memory_bytes", st.get("cache_size_bytes")),
               vocab_bytes=st.get("vocab_bytes"), store_entries=st.get("store_entries"))
    print("ROW " + json.dumps(row), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--child", default=None, help=argparse.SUPPRESS)
    p.add_argument("--tokenizer", default="gpt2")
    p.add_argument("--engines", nargs="+", default=["cached_cpp", "toolgrammar_cpp", "xgrammar@max_threads=1"])
    p.add_argument("--workload", default="synthetic")
    p.add_argument("--n-tools", nargs="+", type=int, default=[4, 32])
    p.add_argument("--overlap", nargs="+", default=["medium"])
    p.add_argument("--mode", nargs="+", default=["static", "dynamic"])
    p.add_argument("--complexity", nargs="+", default=["nested"])
    p.add_argument("--requests", type=int, default=10)
    p.add_argument("--pool", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.child:
        child(json.loads(args.child))
        return

    synthetic = args.workload == "synthetic"
    out = None
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        out = open(args.out, "a")
    for rep, mode, complexity, overlap, n, engine in itertools.product(
            range(args.repeats), args.mode, args.complexity if synthetic else ["-"],
            args.overlap if synthetic else ["-"], args.n_tools, args.engines):
        cfg = {"engine": engine, "tokenizer": args.tokenizer, "workload": args.workload, "mode": mode,
               "overlap": overlap, "complexity": complexity, "n_tools": n, "requests": args.requests,
               "pool": max(args.pool, 2 * n), "seed": args.seed + rep, "rep": rep}
        res = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", json.dumps(cfg)],
                             capture_output=True, text=True)
        rows = [line[4:] for line in res.stdout.splitlines() if line.startswith("ROW ")]
        if res.returncode != 0 or not rows:
            raise RuntimeError(f"child failed for {cfg}:\n{res.stderr[-2000:]}")
        row = json.loads(rows[0])
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        if out:
            out.write(json.dumps(row) + "\n")
            out.flush()
    if out:
        out.close()


if __name__ == "__main__":
    main()
