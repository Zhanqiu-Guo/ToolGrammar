"""Check what the request-stream benchmark times.

``bench_compile.py`` reports the grammar time of a request as its compilation plus all mask
calls. It does not time matcher construction or ``accept_token``. An engine that defers work
could hide it there, so this script times every grammar call of the same request streams and
reports where the lazy engine builds its argument grammars.

    python scripts/check_timed_calls.py [engine ...] > results/<run>/timed_calls.txt

Columns are means over warm requests in ms: ``timed`` = compile + masks (the benchmark's number),
``all`` = compile + matcher construction + masks + accepts.
"""
import collections
import random
import sys
import time

import _bootstrap  # noqa: F401
import numpy as np
from transformers import AutoTokenizer
import bench_compile as bc
from toolgrammar.grammar import TokenizerInfo, allocate_bitmask, get_engine
from toolgrammar.grammar.tokenizer_info import TOKENIZERS
from toolgrammar.grammar import cpp as cppmod
from toolgrammar.workloads.instances import dumps, random_instance
from toolgrammar.workloads.tool_call import normalize_tool

LAZY = collections.Counter()        # where LazyRule was raised: fn name -> count
LAZY_S = collections.Counter()      # seconds spent building, by fn name


def _retry(self, fn, *args):
    name = getattr(fn, "__name__", type(fn).__name__)
    core = cppmod._core()
    while True:
        try:
            return fn(*args)
        except core.LazyRule as e:
            if self._on_lazy is None:
                raise
            t = time.perf_counter()
            self._on_lazy(int(str(e)))
            LAZY[name] += 1
            LAZY_S[name] += time.perf_counter() - t


cppmod.CppMatcher._retry = _retry


def run_request(engine, tok, info, tools, rng):
    t0 = time.perf_counter()
    compiled = engine.compile_tool_calls(tools)
    t1 = time.perf_counter()
    tool = normalize_tool(rng.choice(tools))
    call = {"name": tool["name"], "arguments": random_instance(tool["parameters"], rng)}
    trace = tok.encode(dumps(call), add_special_tokens=False) + [info.stop_token_ids[0]]
    t2 = time.perf_counter()
    m = engine.matcher(compiled)
    t3 = time.perf_counter()
    bm = allocate_bitmask(info.vocab_size)
    fill = acc = 0.0
    for t in trace:
        s = time.perf_counter()
        m.fill_next_token_bitmask(bm)
        e = time.perf_counter()
        ok = m.accept_token(t)
        f = time.perf_counter()
        fill += e - s
        acc += f - e
        if not ok:
            break
    return {"compile": (t1 - t0) * 1e3, "matcher": (t3 - t2) * 1e3, "fill": fill * 1e3, "accept": acc * 1e3, "steps": len(trace)}


def main():
    tk = "gpt2"
    hf = AutoTokenizer.from_pretrained(TOKENIZERS.get(tk, tk))
    info = TokenizerInfo.from_huggingface(hf)
    engines = sys.argv[1:] or ["toolgrammar_cpp", "toolgrammar_cpp@lazy_tools=false", "toolgrammar_cpp_eager", "cached_cpp",
                               "xgrammar@max_threads=1", "llguidance"]
    cells = [("dynamic", 32, "synthetic", 10), ("disjoint", 32, "synthetic", 10), ("static", 32, "synthetic", 10),
             ("native", 0, "bfcl:live_multiple", 1053)]
    print(f"{'engine':34s} {'stream':10s} {'compile':>8s} {'matcher':>8s} {'fill':>8s} {'accept':>8s} | {'timed':>7s} {'all':>7s}  lazy raised in")
    for mode, n, workload, nreq in cells:
        for name in engines:
            tot = collections.defaultdict(list)
            LAZY.clear(); LAZY_S.clear()
            seeds = range(5) if mode != "native" else range(1)
            for seed in seeds:
                _bootstrap.settle_gc()
                engine = get_engine(name, info)
                rng = random.Random(seed)
                reqs = [run_request(engine, hf, info, tools, rng)
                        for tools in bc.request_stream(n, "medium", mode, nreq, 2 * n, "nested", seed, workload)]
                warm = reqs[1:]
                for k in ("compile", "matcher", "fill", "accept"):
                    tot[k].append(np.mean([r[k] for r in warm]))
            c, mt, f, a = (float(np.mean(tot[k])) for k in ("compile", "matcher", "fill", "accept"))
            lazy = ", ".join(f"{k}:{v} ({LAZY_S[k] * 1e3 / max(v, 1):.2f} ms each)" for k, v in LAZY.items()) or "-"
            print(f"{name:34s} {mode:10s} {c:8.3f} {mt:8.3f} {f:8.3f} {a:8.3f} | {c + f:7.3f} {c + mt + f + a:7.3f}  {lazy}", flush=True)


if __name__ == "__main__":
    main()
