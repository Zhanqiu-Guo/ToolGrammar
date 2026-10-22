"""Engine microbenchmark: compile time + per-step mask latency, no model.

Replays tokenized random valid tool calls through each engine.

    python scripts/bench_mask.py --engines xgrammar --tokenizers gpt2 llama3 \
        --tools synthetic:16:nested:high bfcl:multiple:32 --out results/mask.jsonl
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os
import random

from transformers import AutoTokenizer

from toolgrammar.cli_common import load_tools
from toolgrammar.eval.replay import ReplayStats, make_traces, replay
from toolgrammar.grammar import TokenizerInfo, get_engine
from toolgrammar.grammar.tokenizer_info import TOKENIZERS
from toolgrammar.workloads import tool_call_schema
from toolgrammar.workloads.instances import random_tagged_text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engines", nargs="+", default=["xgrammar"])
    p.add_argument("--tokenizers", nargs="+", default=["gpt2"])
    p.add_argument("--tools", nargs="+", default=["demo", "synthetic:16:nested:high"])
    p.add_argument("--traces", type=int, default=20)
    p.add_argument("--check-against", default=None, help="reference engine for bit-exact mask diffing")
    p.add_argument("--format", default="json", choices=["json", "tags"],
                   help="json: one tool call; tags: free text with <function=NAME>{...}</function> calls")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    rows = []
    for tk in args.tokenizers:
        hf = AutoTokenizer.from_pretrained(TOKENIZERS.get(tk, tk))
        info = TokenizerInfo.from_huggingface(hf)
        ref = get_engine(args.check_against, info) if args.check_against else None
        for spec in args.tools:
            tools = load_tools(spec)
            schema = tool_call_schema(tools)
            if args.format == "tags":
                rng = random.Random(0)
                traces = [hf.encode(random_tagged_text(tools, rng), add_special_tokens=False) + [info.stop_token_ids[0]]
                          for _ in range(args.traces)]
            else:
                traces = make_traces(hf, schema, args.traces, info.stop_token_ids[0])
            for name in args.engines:
                engine = get_engine(name, info)
                compile = (lambda e: e.compile_tool_tags(tools)) if args.format == "tags" else (lambda e: e.compile_tool_calls(tools))
                compiled = compile(engine)
                ref_compiled = compile(ref) if ref else None
                stats = ReplayStats()
                for tr in traces:
                    replay(engine, compiled, tr, ref, ref_compiled, stats)
                    assert stats.rejected_at is None, f"{name} rejected a valid trace"
                row = {"engine": name, "format": args.format, "tokenizer": tk, "vocab": info.vocab_size, "tools": spec,
                       "n_tools": len(tools), "compile_ms": compiled.compile_s * 1e3,
                       **stats.summary(), **engine.stats()}
                rows.append(row)
                print(json.dumps(row))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
