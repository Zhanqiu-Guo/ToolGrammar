"""Generate one tool call with GPT-2, optionally grammar-constrained.

    python scripts/generate.py --engine xgrammar --query "Weather in Pittsburgh?"
    python scripts/generate.py --model hf --device cpu --engine none
"""
import _bootstrap  # noqa: F401
import argparse
import json

from transformers import AutoTokenizer

from toolgrammar.cli_common import build_model, load_tools
from toolgrammar.decoding import generate, make_sampler
from toolgrammar.eval import validate_tool_call
from toolgrammar.grammar import TokenizerInfo, get_engine
from toolgrammar.workloads import tool_call_prompt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="minitorch", choices=["minitorch", "hf"])
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--no-fused", action="store_true", help="disable hw4 fused softmax/layernorm kernels")
    p.add_argument("--engine", default="xgrammar", help="none | xgrammar | naive | cached | toolgrammar")
    p.add_argument("--tools", default="demo")
    p.add_argument("--format", default="json", choices=["json", "tags"],
                   help="json: output is one tool call; tags: free text with <function=NAME>{...}</function>")
    p.add_argument("--query", default="What's the weather in Pittsburgh in celsius?")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained("gpt2")
    model = build_model(args.model, args.device, not args.no_fused)
    info = TokenizerInfo.from_huggingface(tok, vocab_size=50257)
    tools = load_tools(args.tools)

    matcher = None
    if args.engine != "none":
        engine = get_engine(args.engine, info)
        compiled = engine.compile_tool_tags(tools) if args.format == "tags" else engine.compile_tool_calls(tools)
        print(f"compile: {compiled.compile_s * 1e3:.2f} ms")
        matcher = engine.matcher(compiled)

    ids = tok.encode(tool_call_prompt(tools, args.query))
    res = generate(model, ids, args.max_new_tokens, info.stop_token_ids, matcher,
                   make_sampler(args.temperature, seed=args.seed), tok)
    if args.format == "tags":
        import re
        calls = re.findall(r"<function=([^>]*)>(.*?)</function>", res.text, flags=re.S)
        checks = [validate_tool_call(json.dumps({"name": n, "arguments": json.loads(a)}), tools) for n, a in calls]
        valid, err = all(c[0] for c in checks), "; ".join(c[1] for c in checks if not c[0])
    else:
        valid, err = validate_tool_call(res.text.strip(), tools)
    print(res.text)
    print(json.dumps({
        "finish_reason": res.finish_reason, "valid": valid, "error": err,
        "prompt_tokens": len(ids), "new_tokens": len(res.output_ids),
        "prefill_ms": res.prefill_s * 1e3, "tokens_per_s": res.tokens_per_s,
        "mask_ms_per_step": res.mask_s * 1e3 / max(len(res.steps), 1),
    }, indent=2))


if __name__ == "__main__":
    main()
