"""Engine microbenchmark: compile time + per-step mask latency, no model.

Replays tokenized random valid tool calls through each engine.

    python scripts/bench_mask.py --engines xgrammar --tokenizers gpt2 llama3 \
        --tools synthetic:16:nested:high bfcl:multiple:32 --out results/mask.jsonl

External engines (``llguidance``, ``outlines``, ``lmfe``) generate their own JSON language: they
cannot be used with ``--check-against``, and a valid trace they reject is counted in
``rejected_traces`` instead of failing the run.

With ``--compile-timeout S`` every (engine, tokenizer, tool set) cell runs in its own process. A
cell whose engine construction + compile takes longer than S seconds, or whose process exceeds
``--memory-limit-gb``, is killed and recorded as a row with ``"status": "timeout"`` / ``"oom"``
(``"error"`` if the cell raised or crashed) and the run continues.
"""
import _bootstrap
import argparse
import json
import os
import queue
import random
import subprocess
import sys
import threading
import time

from transformers import AutoTokenizer

from toolgrammar.cli_common import load_tools
from toolgrammar.eval.replay import ReplayStats, make_traces, replay
import toolgrammar.grammar as _grammar
from toolgrammar.grammar import TokenizerInfo, get_engine, parse_engine_spec
from toolgrammar.grammar.tokenizer_info import TOKENIZERS
from toolgrammar.workloads import tool_call_schema, undispatched_tool_call_schema

try:
    from toolgrammar.workloads.tool_call import normalize_tools
except ImportError:      # checkouts before the final evaluation (TOOLGRAMMAR_ROOT)
    def normalize_tools(tools):
        return tools
from toolgrammar.workloads.instances import random_tagged_text

MARK = "@@bench_mask "          # prefix of the child's protocol lines on stdout


EXTERNAL_ENGINES = getattr(_grammar, "EXTERNAL_ENGINES", frozenset())     # absent in older checkouts


def load_tokenizer(tk):
    hf = AutoTokenizer.from_pretrained(TOKENIZERS.get(tk, tk))
    return hf, TokenizerInfo.from_huggingface(hf)


def load_traces(hf, info, spec, fmt, n, seed):
    tools = normalize_tools(load_tools(spec))        # once, outside the timed compile
    if fmt == "tags":
        rng = random.Random(seed)
        traces = [hf.encode(random_tagged_text(tools, rng), add_special_tokens=False) + [info.stop_token_ids[0]]
                  for _ in range(n)]
    else:
        traces = make_traces(hf, tool_call_schema(tools), n, info.stop_token_ids[0], seed=seed)
    return tools, traces


def run_cell(name, info, tools, traces, fmt, ref=None, on_compiled=None):
    """Compile ``tools`` with engine ``name`` and replay ``traces``: the measured columns of one row."""
    external = parse_engine_spec(name)[0] in EXTERNAL_ENGINES
    if external and ref is not None:
        raise ValueError(f"{name}: an external engine's masks cannot be diffed against a reference (--check-against)")
    _bootstrap.settle_gc()
    engine = get_engine(name, info)
    if fmt == "tags":
        compile = lambda e: e.compile_tool_tags(tools)
    elif fmt == "undispatched":
        compile = lambda e: e.compile_json_schema(undispatched_tool_call_schema(tools))
    else:
        compile = lambda e: e.compile_tool_calls(tools)
    compiled = compile(engine)
    if on_compiled is not None:
        on_compiled()
    ref_compiled = compile(ref) if ref else None
    stats = ReplayStats()
    rejected = 0
    for tr in traces:
        replay(engine, compiled, tr, ref, ref_compiled, stats)
        if external:                 # own JSON language: report rejected valid traces
            rejected += stats.rejected_at is not None
            stats.rejected_at = None
        else:
            assert stats.rejected_at is None, f"{name} rejected a valid trace"
    row = {"compile_ms": compiled.compile_s * 1e3, **stats.summary(), **engine.stats()}
    if external:
        row["rejected_traces"] = rejected
    return row


def child(cfg):
    """One cell in this process; progress and the result go to stdout as ``MARK`` + JSON lines."""
    def emit(event, **data):
        print(MARK + json.dumps({"event": event, **data}), flush=True)

    hf, info = load_tokenizer(cfg["tokenizer"])
    ref = get_engine(cfg["check_against"], info) if cfg["check_against"] else None
    tools, traces = load_traces(hf, info, cfg["tools"], cfg["format"], cfg["traces"], cfg["seed"])
    emit("ready")
    t = time.perf_counter()
    try:
        row = run_cell(cfg["engine"], info, tools, traces, cfg["format"], ref,
                       lambda: emit("compiled", elapsed_s=time.perf_counter() - t))
    except Exception as e:
        emit("error", error=f"{type(e).__name__}: {e}")
        return
    emit("row", row=row)


def _peak_rss_mb(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def run_guarded(cfg, timeout_s, memory_gb):
    """Run one cell in a child process; kill it on a compile timeout or when it grows past the limit.

    The clock runs from the child's ``ready`` line (tokenizer and traces loaded) to its ``compiled``
    line, so it covers engine construction and compile but not the replay. Returns the measured
    columns plus ``status`` and ``peak_rss_mb`` (peak resident memory of the whole child process,
    Python and its imports included; polled every 50 ms).
    """
    proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", json.dumps(cfg)],
                            stdout=subprocess.PIPE, text=True)
    lines = queue.Queue()

    def pump():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    out, deadline, peak = None, None, 0.0
    while out is None:
        try:
            line = lines.get(timeout=0.05)
        except queue.Empty:
            line = ""
        if line is None:                                  # child exited without a result
            out = {"status": "error", "error": f"exit code {proc.wait()}"}
        elif line.startswith(MARK):
            msg = json.loads(line[len(MARK):])
            if msg["event"] == "ready":
                deadline = time.monotonic() + timeout_s
            elif msg["event"] == "compiled":
                deadline = None
                if msg["elapsed_s"] > timeout_s:          # finished between two polls, but too late
                    out = {"status": "timeout", "compile_timeout_s": timeout_s}
            elif msg["event"] == "row":
                out = {**msg["row"], "status": "ok"}
            elif msg["event"] == "error":
                out = {"status": "error", "error": msg["error"]}
        peak = max(peak, _peak_rss_mb(proc.pid))
        if out is None and peak > memory_gb * 1024:
            out = {"status": "oom", "memory_limit_gb": memory_gb}
        elif out is None and deadline is not None and time.monotonic() > deadline:
            out = {"status": "timeout", "compile_timeout_s": timeout_s}
    if out["status"] in ("oom", "timeout"):
        proc.kill()
    proc.wait()
    return {**out, "peak_rss_mb": peak}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engines", nargs="+", default=["xgrammar"])
    p.add_argument("--tokenizers", nargs="+", default=["gpt2"])
    p.add_argument("--tools", nargs="+", default=["demo", "synthetic:16:nested:high"])
    p.add_argument("--traces", type=int, default=20)
    p.add_argument("--check-against", default=None, help="reference engine for bit-exact mask diffing")
    p.add_argument("--format", default="json", choices=["json", "tags", "undispatched"],
                   help="json: one tool call; tags: free text with <function=NAME>{...}</function> calls; "
                        "undispatched: ablation where name and arguments are not tied (no dispatch)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1, help="repeat with seeds seed, seed+1, ...")
    p.add_argument("--compile-timeout", type=float, default=None, metavar="S",
                   help="run every cell in its own process and record status=timeout if engine construction + "
                        "compile takes longer than S seconds (default: no guard, everything in this process)")
    p.add_argument("--memory-limit-gb", type=float, default=8.0,
                   help="with --compile-timeout: record status=oom if the cell's process exceeds this much memory")
    p.add_argument("--out", default=None)
    p.add_argument("--child", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.child:
        return child(json.loads(args.child))

    rows = []
    for rep_i in range(args.repeats):
      seed = args.seed + rep_i
      for tk in args.tokenizers:
          hf, info = load_tokenizer(tk)
          guarded = args.compile_timeout is not None
          ref = get_engine(args.check_against, info) if args.check_against and not guarded else None
          for spec in args.tools:
              tools, traces = load_traces(hf, info, spec, args.format, args.traces, seed)
              for name in args.engines:
                  if guarded:
                      cfg = {"engine": name, "tokenizer": tk, "tools": spec, "format": args.format,
                             "traces": args.traces, "seed": seed, "check_against": args.check_against}
                      cell = run_guarded(cfg, args.compile_timeout, args.memory_limit_gb)
                  else:
                      cell = run_cell(name, info, tools, traces, args.format, ref)
                  row = {"engine": name, "format": args.format, "rep": rep_i, "seed": seed, "tokenizer": tk, "vocab": info.vocab_size, "tools": spec,
                         "n_tools": len(tools), **cell}
                  rows.append(row)
                  print(json.dumps(row))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
