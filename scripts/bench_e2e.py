"""End-to-end decoding benchmark with GPT-2 (124M).

For each engine (``none`` = unconstrained), runs the same prompts and reports throughput,
grammar overhead per decode step, a per-phase breakdown of the step, and the schema-valid rate.

    python scripts/bench_e2e.py --engines none xgrammar --tools demo --n 8
    python scripts/bench_e2e.py --tools bfcl:multiple --bfcl-queries --n 20
    python scripts/bench_e2e.py --format tags --engines none toolgrammar_cpp xgrammar      # free text + tagged calls
    python scripts/bench_e2e.py --model hf --apply argmax --overlap --engines toolgrammar_cpp
"""
import _bootstrap
import argparse
import json
import os

import numpy as np
from transformers import AutoTokenizer

from toolgrammar.cli_common import build_model, load_tools
from toolgrammar.decoding import generate
from toolgrammar.eval import validate_tagged_text, validate_tool_call
from toolgrammar.eval.sysinfo import load_snapshot, system_info
from toolgrammar.grammar import TokenizerInfo, get_engine
from toolgrammar.grammar.structural_tag import TRIGGER
from toolgrammar.workloads import load_bfcl, tool_call_prompt, undispatched_tool_call_schema, user_query

# Two queries per demo tool (weather, search, calendar, email), all distinct.
DEMO_QUERIES = [
    "What's the weather in Pittsburgh in celsius?",
    "Search the web for grammar-constrained decoding papers.",
    "Schedule a project sync tomorrow from 3pm to 4pm.",
    "Email Alice that the report is ready.",
    "How hot is it in Tokyo right now, in fahrenheit?",
    "Find recent news about the Pittsburgh Steelers, at most 5 results.",
    "Book a team lunch on Friday from noon to 1pm in New York.",
    "Send Bob and Carol a high priority email saying the server is down.",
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


def compile_for(engine, tools, args):
    if args.format == "tags":
        return engine.compile_tool_tags(tools)
    if args.grammar == "undispatched":
        return engine.compile_json_schema(undispatched_tool_call_schema(tools))
    return engine.compile_tool_calls(tools)


def run_engine(name, model, tok, info, reqs, args):
    _bootstrap.settle_gc()
    engine = get_engine(name, info) if name != "none" else None
    res_list, valid, with_call, calls, compile_s, samples = [], 0, 0, 0, 0.0, []
    for tools, query in reqs:
        matcher = None
        if engine is not None:
            compiled = compile_for(engine, tools, args)
            compile_s += compiled.compile_s
            matcher = engine.matcher(compiled)
        prefix, stop_fn = [], None
        if args.format == "tags":
            if args.force_call:
                prefix = tok.encode(" " + TRIGGER)      # the template opens the call; the model picks the tool
            # one call per request: stop once a complete, valid call is out
            stop_fn = lambda out, tools=tools: (tok.decode(out[-1:]).rstrip().endswith(">")
                                                and validate_tagged_text(tok.decode(out), tools)[2] > 0)
        ids = tok.encode(tool_call_prompt(tools, query, format=args.format))
        ids = ids[-(1024 - args.max_new_tokens - len(prefix)):]
        r = generate(model, ids, args.max_new_tokens, info.stop_token_ids, matcher, tokenizer=tok,
                     apply=args.apply, overlap=args.overlap, prefix_ids=prefix, stop_fn=stop_fn)
        if args.format == "tags":
            # well formed: every trigger in the text starts a complete call with valid arguments
            ok, _, n_calls = validate_tagged_text(r.text, tools)
            calls += n_calls
            with_call += bool(ok and n_calls)
            ok = bool(ok and n_calls)
        else:
            ok = validate_tool_call(r.text.strip(), tools)[0]
        valid += ok
        res_list.append(r)
        if len(samples) < 3:
            samples.append(r.text[:200])
    steps = [s for r in res_list for s in r.steps]
    dsteps = [s for r in res_list for s in r.decode_steps]          # steps with a forward pass
    n_tok = sum(len(r.output_ids) for r in res_list)
    decode_s = sum(r.decode_s for r in res_list)
    mask_s = sum(r.mask_s for r in res_list)
    n_steps = len(steps)
    ms = lambda f, ss=steps: float(np.mean([f(s) for s in ss]) * 1e3) if ss else 0.0
    grammar = np.array([s.grammar_s for s in steps]) * 1e3
    d_time = sum(s.total_s for s in dsteps)
    row = {
        "engine": name, "grammar": args.grammar, "format": args.format, "model": args.model, "device": args.device,
        "fused": not args.no_fused, "apply": args.apply, "overlap": args.overlap, "force_call": args.force_call,
        "tools": args.tools, "requests": len(res_list), "valid_rate": valid / len(res_list),
        # outputs cut off by --max-new-tokens are invalid JSON even when constrained
        "finish_reasons": {k: sum(r.finish_reason == k for r in res_list) for k in ("stop", "length", "grammar_error")},
        "tokens": n_tok, "steps": n_steps,
        # tokens_per_s counts the first token, whose logits come from the prefill (kept for
        # continuity with earlier runs); decode_tokens_per_s only counts steps with a forward pass
        "tokens_per_s": n_tok / decode_s if decode_s else 0.0,
        "decode_tokens_per_s": len(dsteps) / d_time if d_time else 0.0,
        "step_ms": ms(lambda s: s.total_s, dsteps),
        "forward_ms_per_step": sum(s.forward_s for s in steps) * 1e3 / n_steps,
        "forward_ms": ms(lambda s: s.forward_s, dsteps),
        "fill_ms": ms(lambda s: s.mask_fill_s), "fill_wait_ms": ms(lambda s: s.mask_wait_s),
        "apply_ms": ms(lambda s: s.mask_apply_s), "sample_ms": ms(lambda s: s.sample_s),
        "accept_ms": ms(lambda s: s.accept_s),
        "mask_ms_per_step": mask_s * 1e3 / n_steps,
        "mask_ms_p50": float(np.percentile(grammar, 50)), "mask_ms_p99": float(np.percentile(grammar, 99)),
        "mask_ms_max": float(grammar.max()),
        "fill_ms_max": float(max(s.mask_fill_s for s in steps) * 1e3),
        "mask_frac": mask_s / decode_s if decode_s else 0.0,
        "prefill_ms_mean": float(np.mean([r.prefill_s for r in res_list]) * 1e3),
        "compile_ms_total": compile_s * 1e3,
        "samples": samples,
    }
    if args.format == "tags":
        # valid_rate already means: at least one call and every call valid
        row.update({"calls": calls, "valid_with_call_rate": with_call / len(res_list)})
    return row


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
    p.add_argument("--format", default="json", choices=["json", "tags"],
                   help="json: the output is one tool call; tags: free text with <function=NAME>{...}</function> calls")
    p.add_argument("--force-call", action="store_true",
                   help="tags only: start the output with the trigger <function= (a required tool call)")
    p.add_argument("--apply", default="numpy", choices=["numpy", "cpp", "auto", "argmax"],
                   help="how the mask is applied to the logits (see toolgrammar.decoding.generate)")
    p.add_argument("--overlap", action="store_true", help="compute each mask in a worker thread during the forward pass")
    p.add_argument("--rep", type=int, default=0, help="first repetition index recorded in the output")
    p.add_argument("--repeats", type=int, default=1, help="run everything this many times (same model instance)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.format == "tags" and args.grammar != "dispatched":
        p.error("--grammar undispatched only applies to --format json")

    tok = AutoTokenizer.from_pretrained("gpt2")
    info = TokenizerInfo.from_huggingface(tok, vocab_size=50257)
    model = build_model(args.model, args.device, not args.no_fused)
    reqs = list(requests(args))
    env = system_info()
    print(json.dumps({"env": env}), flush=True)

    # warm up kernels / numba JIT
    for _ in range(args.warmup):
        generate(model, tok.encode("Hello"), 4, info.stop_token_ids)

    out = None
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        out = open(args.out, "a")
    for rep in range(args.rep, args.rep + args.repeats):
        for name in args.engines:
            before = load_snapshot(gpu=True)
            row = run_engine(name, model, tok, info, reqs, args)
            row.update({"rep": rep, "commit": env["commit"], "gpu": env.get("gpu"), **before})
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "samples"}),
                  flush=True)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()
    if out:
        out.close()


if __name__ == "__main__":
    main()
