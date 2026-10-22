"""End-to-end decoding benchmark with GPT-2 (124M).

For each engine (``none`` = unconstrained), runs the same prompts and reports
throughput, overhead vs. unconstrained, and schema-valid rate.

    python scripts/bench_e2e.py --engines none xgrammar --tools demo --n 8
    python scripts/bench_e2e.py --tools bfcl:multiple --bfcl-queries --n 20
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os

import numpy as np
from transformers import AutoTokenizer

from toolgrammar.cli_common import build_model, load_tools
from toolgrammar.decoding import generate
from toolgrammar.eval import validate_tool_call
from toolgrammar.grammar import TokenizerInfo, get_engine
from toolgrammar.workloads import load_bfcl, tool_call_prompt, undispatched_tool_call_schema, user_query

DEMO_QUERIES = [
    "What's the weather in Pittsburgh in celsius?",
    "Search the web for grammar-constrained decoding papers.",
    "Schedule a project sync tomorrow from 3pm to 4pm.",
    "Email Alice that the report is ready.",
]


def requests(args):
    """Yield (tools, query) pairs."""
    if args.bfcl_queries:
        cat = args.tools.split(":")[1] if ":" in args.tools else "multiple"
        for ex in load_bfcl(cat)[: args.n]:
            yield ex["function"], user_query(ex)
    else:
        tools = load_tools(args.tools)
        for i in range(args.n):
            yield tools, DEMO_QUERIES[i % len(DEMO_QUERIES)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="minitorch", choices=["minitorch", "hf"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-fused", action="store_true")
    p.add_argument("--engines", nargs="+", default=["none", "xgrammar"])
    p.add_argument("--tools", default="demo")
    p.add_argument("--bfcl-queries", action="store_true")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--grammar", default="dispatched", choices=["dispatched", "undispatched"],
                   help="undispatched: ablation where name and arguments are not tied (no dispatch)")
    p.add_argument("--rep", type=int, default=0, help="repetition index recorded in the output")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained("gpt2")
    info = TokenizerInfo.from_huggingface(tok, vocab_size=50257)
    model = build_model(args.model, args.device, not args.no_fused)
    reqs = list(requests(args))

    # warm up kernels / numba JIT
    for _ in range(args.warmup):
        generate(model, tok.encode("Hello"), 4, info.stop_token_ids)

    rows = []
    for name in args.engines:
        engine = get_engine(name, info) if name != "none" else None
        res_list, valid, compile_s = [], 0, 0.0
        for tools, query in reqs:
            matcher = None
            if engine is not None:
                compiled = (engine.compile_json_schema(undispatched_tool_call_schema(tools))
                            if args.grammar == "undispatched" else engine.compile_tool_calls(tools))
                compile_s += compiled.compile_s
                matcher = engine.matcher(compiled)
            ids = tok.encode(tool_call_prompt(tools, query))[-(1024 - args.max_new_tokens):]
            r = generate(model, ids, args.max_new_tokens, info.stop_token_ids, matcher, tokenizer=tok)
            valid += validate_tool_call(r.text.strip(), tools)[0]
            res_list.append(r)
        n_tok = sum(len(r.output_ids) for r in res_list)
        decode_s = sum(r.decode_s for r in res_list)
        fwd_s = sum(s.forward_s for r in res_list for s in r.steps)
        mask_s = sum(r.mask_s for r in res_list)
        n_steps = sum(len(r.steps) for r in res_list)
        row = {
            "engine": name, "grammar": args.grammar, "rep": args.rep, "model": args.model, "device": args.device, "fused": not args.no_fused,
            "tools": args.tools, "requests": len(res_list), "valid_rate": valid / len(res_list),
            # outputs cut off by --max-new-tokens are invalid JSON even when constrained
            "finish_reasons": {k: sum(r.finish_reason == k for r in res_list) for k in ("stop", "length", "grammar_error")},
            "tokens": n_tok, "tokens_per_s": n_tok / decode_s if decode_s else 0.0,
            "forward_ms_per_step": fwd_s * 1e3 / n_steps, "mask_ms_per_step": mask_s * 1e3 / n_steps,
            "mask_frac": mask_s / decode_s if decode_s else 0.0,
            "prefill_ms_mean": float(np.mean([r.prefill_s for r in res_list]) * 1e3),
            "compile_ms_total": compile_s * 1e3,
        }
        rows.append(row)
        print(json.dumps(row))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
