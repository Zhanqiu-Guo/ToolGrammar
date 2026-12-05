"""Tables and in-text numbers of the final report, from one results directory.

    python scripts/make_tables.py results/<run> --out reports/final/gen

Writes ``tab_*.tex`` (table bodies) and ``numbers.tex`` (one ``\\newcommand`` per number quoted
in the text), so no number in the report is typed by hand. ``--show`` prints the tables as text.
"""
import _bootstrap  # noqa: F401
import argparse
import gzip
import json
import os
import re
from collections import defaultdict

import numpy as np

XG1 = "xgrammar@max_threads=1"
XGR = ("xgrammar", XG1, "xgrammar@max_threads=2", "xgrammar@max_threads=4")
NOLAZY = "toolgrammar_cpp@lazy_tools=false"
NA = "n/a"          # a cell or number that was not measured


def load(run, name):
    path = os.path.join(run, name)
    if not os.path.exists(path):
        return []
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        return [json.loads(line) for line in f if line.strip() and not line.startswith('{"env"')]


def stats(rows, metric):
    v = np.array([r[metric] for r in rows if r.get(metric) is not None], dtype=float)
    v = v[~np.isnan(v)]
    if not len(v):
        return float("nan"), 0.0, 0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)


def sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def fmt(x, digits=None):
    """Three significant digits (or fixed ``digits``), no trailing noise."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return NA
    if digits is not None:
        return f"{x:.{digits}f}"
    ax = abs(x)
    if ax >= 100:
        return f"{x:,.0f}".replace(",", "{,}")
    if ax >= 10:
        return f"{x:.1f}"
    if ax >= 1:
        return f"{x:.2f}"
    return f"{x:.2f}" if ax >= 0.095 else f"{x:.3f}"


class Numbers:
    """Named numbers -> numbers.tex. Names use letters only (TeX macro names)."""

    def __init__(self):
        self.items = {}

    def add(self, name, value, digits=None, text=None):
        assert re.fullmatch(r"[A-Za-z]+", name), name
        self.items[name] = text if text is not None else fmt(value, digits)
        return value

    def tex(self):
        return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(self.items.items()))


def best_xgr(rows, metric, **kw):
    """XGrammar at its best thread setting for this configuration: (mean, variant)."""
    best = (float("nan"), None)
    for v in XGR:
        m, _, n = stats(sel(rows, engine=v, **kw), metric)
        if n and not (m >= best[0]):
            best = (m, v)
    return best


# ------------------------------------------------------------------ Table: mask latency
def table_mask(run, num, tools="bfcl:multiple:32"):
    own = load(run, "mask_json.jsonl")
    py = load(run, "mask_python.jsonl")
    naive = load(run, "mask_naive.jsonl")
    ext = [r for r in load(run, "mask_external.jsonl") if r.get("status", "ok") == "ok"]
    rows_spec = [("Naive (Python)", naive, "naive", "naive"), ("Cached (Python)", py, "cached", "cachedpy"),
                 ("Stage 2 (C++)", own, "cached_cpp", "stagetwo"),
                 ("\\sys{}, no JIT", own, "toolgrammar_cpp_eager", "tgeager"),
                 ("\\sys{}, eager grammars", own, NOLAZY, "tgnolazy"), ("\\sys{}", own, "toolgrammar_cpp", "tg"),
                 ("XGrammar 0.2.8", own, XG1, "xgr"), ("llguidance", ext, "llguidance", "llg"),
                 ("llguidance, full masks", ext, "llguidance@forcing=false", "llgfull"),
                 ("Outlines", ext, "outlines", "outlines"), ("lm-format-enforcer", ext, "lmfe", "lmfe")]
    lines, text = [], []
    for label, src, eng, key in rows_spec:
        cells = []
        for tk, tkname in (("gpt2", "G"), ("llama3", "L")):
            rows = sel(src, engine=eng, tokenizer=tk, tools=tools)
            vals = [stats(rows, m)[0] for m in ("compile_ms", "mask_us_p50", "mask_us_mean", "mask_us_p99")]
            for m, v in zip(("Compile", "Pfifty", "Mean", "Pninetynine"), vals):
                num.add(f"mask{key}{tkname}{m}", v)
            cells += [fmt(v) for v in vals]
        if any(c != NA for c in cells):
            lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
            text.append(f"{label:28s} " + " ".join(f"{c:>9s}" for c in cells))
        if key in ("xgr", "tg"):
            lines.append("\\midrule")
    rej = sel(ext, engine="lmfe", tools=tools)
    if rej:
        num.add("lmfeRejected", sum(r.get("rejected_traces", 0) for r in rej), 0)
        num.add("lmfeTraces", sum(r.get("traces", 20) for r in rej), 0)
    return "\n".join(lines), text


# ------------------------------------------------------------------ Table: request streams
STREAM_ROWS = [("\\sys{}", "toolgrammar_cpp", "tg"), ("\\quad eager grammars", NOLAZY, "tgnolazy"),
               ("\\quad no JIT", "toolgrammar_cpp_eager", "tgeager"), ("Stage 2 (C++)", "cached_cpp", "stagetwo"),
               ("XGrammar, 1 thread", XG1, "xgrone"), ("\\quad best threads", "BEST", "xgr"),
               ("\\quad main, JIT", "MAINJIT", "xgrjit"), ("llguidance", "llguidance", "llg")]


def stream_value(main, xmain, eng, metric, **kw):
    if eng == "BEST":
        return best_xgr(main, metric, **kw)[0]
    if eng == "MAINJIT":
        return stats(sel(xmain, engine="xgrammar@max_threads=1,jit=true", **kw), metric)[0]
    return stats(sel(main, engine=eng, **kw), metric)[0]


def table_stream(run, num, n=32):
    main = [r for r in load(run, "stream_main.jsonl") if r["tokenizer"] == "gpt2"]
    xmain = load(run, "stream_xgr_main.jsonl")
    bfcl = [r for r in load(run, "stream_bfcl.jsonl") if r["tokenizer"] == "gpt2" and r["mode"] == "native"]
    llama = load(run, "stream_llama3.jsonl")
    lines, text = [], []
    for label, eng, key in STREAM_ROWS:
        cols = [("Cold", stream_value(main, xmain, eng, "cold_total_ms", mode="static", n_tools=n)),
                ("Static", stream_value(main, xmain, eng, "warm_total_ms", mode="static", n_tools=n)),
                ("Dynamic", stream_value(main, xmain, eng, "warm_total_ms", mode="dynamic", n_tools=n)),
                ("Disjoint", stream_value(main, xmain, eng, "warm_total_ms", mode="disjoint", n_tools=n)),
                ("LlamaDynamic", stream_value(llama, [], eng, "warm_total_ms", mode="dynamic", n_tools=n)),
                ("Bfcl", stream_value(bfcl, [], eng, "warm_total_ms"))]
        for name, v in cols:
            num.add(f"stream{key}{name}", v)
        cells = [fmt(v) for _, v in cols]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        text.append(f"{label:28s} " + " ".join(f"{c:>9s}" for c in cells))
        if key in ("stagetwo", "xgrjit"):
            lines.append("\\midrule")
    # scaling numbers quoted in the text
    for nn, nname in ((4, "Four"), (32, "ThirtyTwo"), (128, "OneTwentyEight")):
        for mode in ("static", "dynamic", "disjoint"):
            tg = stats(sel(main, engine="toolgrammar_cpp", mode=mode, n_tools=nn), "warm_total_ms")[0]
            xg = best_xgr(main, "warm_total_ms", mode=mode, n_tools=nn)[0]
            llg = stats(sel(main, engine="llguidance", mode=mode, n_tools=nn), "warm_total_ms")[0]
            m = mode.capitalize()
            num.add(f"scale{m}{nname}Tg", tg)
            num.add(f"scale{m}{nname}Xgr", xg)
            num.add(f"scale{m}{nname}Llg", llg)
            num.add(f"ratio{m}{nname}Xgr", xg / tg, 1 if xg / tg < 10 else 0)
            num.add(f"ratio{m}{nname}Llg", llg / tg, 1)
        # the first request on a fresh engine, in full (its first mask alone would favour a lazy engine)
        cold_tg = stats(sel(main, engine="toolgrammar_cpp", mode="static", n_tools=nn), "cold_total_ms")[0]
        cold_xg = best_xgr(main, "cold_total_ms", mode="static", n_tools=nn)[0]
        num.add(f"cold{nname}Tg", cold_tg)
        num.add(f"cold{nname}Xgr", cold_xg)
        num.add(f"ratioCold{nname}Xgr", cold_xg / cold_tg, 1 if cold_xg / cold_tg < 10 else 0)
    # the BFCL stream by phase: its first 100 requests, and the median of the rest
    for eng, ename in (("toolgrammar_cpp", "Tg"), (NOLAZY, "Nolazy"), (XG1, "Xgr"), ("llguidance", "Llg")):
        series = [np.asarray(r["req_total_ms"]) for r in sel(bfcl, engine=eng) if r.get("req_total_ms")]
        if series and min(len(x) for x in series) > 300:
            num.add(f"bfclEarly{ename}", float(np.mean([x[:100].mean() for x in series])))
            num.add(f"bfclLate{ename}", float(np.mean([np.median(x[300:]) for x in series])))
            num.add(f"bfclLateMean{ename}", float(np.mean([x[300:].mean() for x in series])))
    # Share of cumulative savings in the first 300 requests, including the cold start.
    times = {}
    for eng in ("toolgrammar_cpp", XG1):
        traces = [r["req_total_ms"] for r in sel(bfcl, engine=eng) if r.get("req_total_ms")]
        if traces and all(len(trace) > 300 for trace in traces):
            times[eng] = np.mean([(sum(t[:300]), sum(t)) for t in traces], axis=0)
    if len(times) == 2:
        early, total = times[XG1] - times["toolgrammar_cpp"]
        if total:
            num.add("bfclEarlySavingsShare", 100 * early / total, 0)
    if bfcl:
        tg = stats(sel(bfcl, engine="toolgrammar_cpp"), "warm_total_ms")[0]
        xg = min(stats(sel(bfcl, engine=v), "warm_total_ms")[0] for v in (XG1, "xgrammar@max_threads=2"))
        num.add("ratioBfclXgr", xg / tg, 2)
        num.add("bfclRejectedLlg", stats(sel(bfcl, engine="llguidance"), "rejected_requests")[0], 0)
        num.add("bfclRequests", bfcl[0]["requests"], 0)
        num.add("bfclToolsPerRequest", stats(bfcl, "n_tools")[0], 1)
        num.add("bfclHitRate", 100 * stats(sel(bfcl, engine="toolgrammar_cpp"), "warm_store_hit_rate")[0], 0)
    return "\n".join(lines), text


# ------------------------------------------------------------------ Table: ablations
ABLATION_ROWS = [("\\sys{}", "toolgrammar_cpp", "full"),
                 ("without lazy tool grammars", NOLAZY, "nolazy"),
                 ("without per-tool compile cache", "toolgrammar_cpp@tool_cache_size=0", "notoolcache"),
                 ("without FOLLOW widening", "toolgrammar_cpp@widen_follow=false", "nowiden"),
                 ("without whole-grammar cache", "toolgrammar_cpp@grammar_cache_size=0", "nogrammarcache"),
                 ("without string prewarm", "toolgrammar_cpp@prewarm=false", "noprewarm"),
                 ("without JIT (all eager)", "toolgrammar_cpp_eager", "eager"),
                 ("without sharing (Stage 2)", "cached_cpp", "stagetwo")]


def table_ablation(run, num, n=32, overlap="medium"):
    rows = [r for r in load(run, "stream_ablation.jsonl") if r["n_tools"] == n and r["overlap"] == overlap]
    lines, text = [], []
    for label, eng, key in ABLATION_ROWS:
        cols = [("Static", stats(sel(rows, engine=eng, mode="static"), "warm_total_ms")[0]),
                ("Dynamic", stats(sel(rows, engine=eng, mode="dynamic"), "warm_total_ms")[0]),
                ("Disjoint", stats(sel(rows, engine=eng, mode="disjoint"), "warm_total_ms")[0]),
                ("Cold", stats(sel(rows, engine=eng, mode="disjoint"), "cold_total_ms")[0]),
                ("MaxMask", stats(sel(rows, engine=eng, mode="disjoint"), "warm_max_mask_ms")[0])]
        for name, v in cols:
            num.add(f"abl{key}{name}", v)
        cells = [fmt(v) for _, v in cols]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        text.append(f"{label:34s} " + " ".join(f"{c:>9s}" for c in cells))
        if key == "full":
            lines.append("\\midrule")
    return "\n".join(lines), text


# ------------------------------------------------------------------ Table: memory
def table_memory(run, num):
    rows = load(run, "memory.jsonl")
    spec = [("\\sys{}", "toolgrammar_cpp", "tg"), ("\\quad eager grammars", NOLAZY, "tgnolazy"),
            ("\\quad no JIT", "toolgrammar_cpp_eager", "tgeager"), ("Stage 2 (C++)", "cached_cpp", "stagetwo"),
            ("XGrammar 0.2.8", XG1, "xgr"), ("llguidance", "llguidance", "llg")]
    lines, text = [], []
    for label, eng, key in spec:
        g = sel(rows, engine=eng, tokenizer="gpt2", workload="synthetic")
        cols = [("Init", stats(sel(g, n_tools=32), "engine_init_ms")[0]),
                ("Engine", stats(sel(g, n_tools=32), "engine_mb")[0]),
                ("Static", stats(sel(g, n_tools=32, mode="static"), "stream_mb")[0]),
                ("Dynamic", stats(sel(g, n_tools=32, mode="dynamic"), "stream_mb")[0]),
                ("DynamicLarge", stats(sel(g, n_tools=128, mode="dynamic"), "stream_mb")[0]),
                ("Bfcl", stats(sel(rows, engine=eng, tokenizer="gpt2", mode="native"), "stream_mb")[0])]
        for name, v in cols:
            num.add(f"mem{key}{name}", v)
        cells = [fmt(v) for _, v in cols]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        text.append(f"{label:28s} " + " ".join(f"{c:>9s}" for c in cells))
    return "\n".join(lines), text


# ------------------------------------------------------------------ Table: end to end
def table_e2e(run, num):
    lines, text = [], []
    spec = [("Unconstrained", "none", "numpy", False, "none"), ("Naive (Python)", "naive", "numpy", False, "naive"),
            ("Stage 2 (C++)", "cached_cpp", "numpy", False, "stagetwo"),
            ("\\sys{} (Python)", "toolgrammar", "numpy", False, "tgpy"),
            ("\\sys{}", "toolgrammar_cpp", "numpy", False, "tg"), ("XGrammar 0.2.8", XG1, "numpy", False, "xgr"),
            ("\\sys{}, C++ apply", "toolgrammar_cpp", "cpp", False, "tgcpp"),
            ("\\quad masked argmax", "toolgrammar_cpp", "argmax", False, "tgargmax"),
            ("\\quad and overlap", "toolgrammar_cpp", "argmax", True, "tgoverlap"),
            ("XGrammar, the same", XG1, "argmax", True, "xgroverlap")]
    data = {m: load(run, f"e2e_{m}.jsonl") for m in ("hf", "minitorch")}
    for label, eng, apply, overlap, key in spec:
        cells, valid_cell = [], NA
        for model, mname in (("hf", "Hf"), ("minitorch", "Mt")):
            rows = [r for r in data[model] if r["engine"] == eng and r["apply"] == apply and r["overlap"] == overlap
                    and r["tools"] == "demo" and r["format"] == "json" and r["grammar"] == "dispatched"]
            if not rows:
                cells += [NA] * 3
                continue
            valid = stats(rows, "valid_rate")[0] * rows[0]["requests"]
            vals = [stats(rows, "decode_tokens_per_s")[0], stats(rows, "mask_ms_per_step")[0] * 1e3,
                    stats(rows, "mask_frac")[0] * 100]
            num.add(f"etoe{key}{mname}Valid", valid, 0)
            num.add(f"etoe{key}{mname}Toks", vals[0])
            num.add(f"etoe{key}{mname}Micros", vals[1])
            num.add(f"etoe{key}{mname}Share", vals[2], 2 if vals[2] < 10 else 1)
            num.add(f"etoe{key}{mname}Compile", stats(rows, "compile_ms_total")[0])
            num.add(f"etoe{key}{mname}Forward", stats(rows, "forward_ms")[0])
            num.add(f"etoe{key}{mname}MaxMask", stats(rows, "mask_ms_max")[0])
            if valid_cell == NA:
                valid_cell = f"{valid:.0f}/{rows[0]['requests']}"
            cells += [fmt(vals[0]), NA if eng == "none" else fmt(vals[1]),
                      NA if eng == "none" else fmt(vals[2], 2 if vals[2] < 10 else 1)]
        if any(c != NA for c in cells):
            if key != "naive":      # five digits of microseconds do not fit the column; the text gives its numbers
                lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
            text.append(f"{label:28s} {valid_cell:>5s} " + " ".join(f"{c:>8s}" for c in cells))
        if key in ("xgr",):
            lines.append("\\midrule")
    # the naive engine with its mask computed during the forward pass (numbers only, no table row)
    for model, mname in (("hf", "Hf"), ("minitorch", "Mt")):
        rows = [r for r in data[model] if r["engine"] == "naive" and r["apply"] == "numpy" and r["overlap"] is True
                and r["tools"] == "demo" and r["format"] == "json" and r["grammar"] == "dispatched"]
        if rows:
            num.add(f"etoenaiveoverlap{mname}Toks", stats(rows, "decode_tokens_per_s")[0])
    # validity of the other workloads (constraint mechanism checks)
    for model, mname in (("hf", "Hf"), ("minitorch", "Mt")):
        rows = data[model]

        def valid(key, **kw):
            r = [x for x in rows if all(x.get(k) == v for k, v in kw.items())]
            if r:
                num.add(f"valid{key}{mname}", stats(r, "valid_rate")[0] * r[0]["requests"], 0)
                num.add(f"valid{key}{mname}Of", r[0]["requests"], 0)

        valid("BfclTg", engine="toolgrammar_cpp", tools="bfcl:multiple", grammar="dispatched", format="json")
        valid("BfclNone", engine="none", tools="bfcl:multiple", grammar="dispatched", format="json")
        valid("BfclUndispatched", engine="toolgrammar_cpp", tools="bfcl:multiple", grammar="undispatched")
        valid("DemoUndispatched", engine="toolgrammar_cpp", tools="demo", grammar="undispatched")
        valid("TagsAnyWs", engine="toolgrammar_cpp", format="tags", force_call=True)
        valid("TagsAnyWsXgr", engine=XG1, format="tags", force_call=True)
        valid("TagsCompact", engine="toolgrammar_cpp@tag_any_whitespace=false", format="tags", force_call=True)
        valid("TagsNone", engine="none", format="tags", force_call=True)
    return "\n".join(lines), text


# ------------------------------------------------------------------ in-text numbers without a table
def extra_numbers(run, num):
    prof, before = load(run, "profile.jsonl"), load(run, "before_profile.jsonl")
    for src, tag in ((before, "Before"), (prof, "After")):
        for eng, ename in (("toolgrammar_cpp", "Tg"), (NOLAZY, "Nolazy")):
            for mode, part, pname in (("dynamic", "warm", "Warm"), ("disjoint", "warm", "New"), ("static", "cold", "Cold")):
                rows = [r[part] for r in src if r["engine"] == eng and r["mode"] == mode and r["n_tools"] == 32
                        and r["tokenizer"] == "gpt2" and part in r]
                if not rows:
                    continue
                for k, kname in (("total_ms", "Total"), ("schema_ms", "Schema"), ("follow_ms", "Follow"),
                                 ("classify_ms", "Classify"), ("lazy_ms", "Lazy"), ("us_per_position", "PerPosition"),
                                 ("steps_per_position", "StepsPerPosition")):
                    vals = [r.get(k) for r in rows if r.get(k) is not None]
                    if vals:
                        num.add(f"prof{tag}{ename}{pname}{kname}", float(np.mean(vals)))
    # store hit rates of the engine that compiles every tool's grammar (rates over all positions of a request)
    main = [r for r in load(run, "stream_main.jsonl") if r["tokenizer"] == "gpt2"]
    grid = load(run, "stream_grid.jsonl")
    for mode in ("dynamic", "disjoint"):
        num.add(f"hit{mode.capitalize()}", 100 * stats(sel(main, engine=NOLAZY, mode=mode, n_tools=32), "warm_store_hit_rate")[0], 0)
    for ov in ("low", "high"):
        rows = sel(grid, engine=NOLAZY, mode="disjoint", n_tools=32, complexity="nested", overlap=ov)
        num.add(f"hitDisjoint{ov.capitalize()}", 100 * stats(rows, "warm_store_hit_rate")[0], 0)
        num.add(f"timeDisjoint{ov.capitalize()}", stats(rows, "warm_total_ms")[0])
    for eng, ename in (("toolgrammar_cpp", "Tg"), (NOLAZY, "Nolazy"), ("toolgrammar_cpp_eager", "Eager"), (XG1, "Xgr")):
        num.add(f"maxMask{ename}", stats(sel(main, engine=eng, mode="dynamic", n_tools=32), "warm_max_mask_ms")[0])
    # the development branch of XGrammar on one thread, without its JIT compilation
    num.add("streamxgrmainDynamic", stats(sel(load(run, "stream_xgr_main.jsonl"), engine=XG1, mode="dynamic", n_tools=32),
                                          "warm_total_ms")[0])
    # dispersion over the repeats: standard deviation relative to the mean, for the cells of the stream table
    rel = []
    for eng in ("toolgrammar_cpp", XG1, "llguidance"):
        for mode in ("static", "dynamic", "disjoint"):
            m, sd, k = stats(sel(main, engine=eng, mode=mode, n_tools=32), "warm_total_ms")
            if k > 1:
                rel.append(100 * sd / m)
    if rel:
        num.add("streamRelSdMin", min(rel), 0)
        num.add("streamRelSdMax", max(rel), 0)
    # share of the mask lists in the memory the engine accounts for, at the end of the BFCL stream
    bfcl = [r for r in load(run, "stream_bfcl.jsonl") if r["tokenizer"] == "gpt2" and r["mode"] == "native"]
    share = [100 * r["store_bytes"] / r["memory_bytes"] for r in sel(bfcl, engine="toolgrammar_cpp")
             if r.get("store_bytes") and r.get("memory_bytes")]
    if share:
        num.add("memMaskShare", float(np.mean(share)), 0)
    mem = load(run, "memory.jsonl")
    llg = sel(mem, engine="llguidance", tokenizer="gpt2")
    if llg:
        num.add("memllgInitMs", stats(llg, "engine_init_ms")[0])
    verify = load(run, "stream_verify.jsonl")
    if verify:
        num.add("verifiedStreamSteps", sum(r["checked_steps"] for r in verify), text=f"{sum(r['checked_steps'] for r in verify):,}".replace(",", "{,}"))
    # steps of our engines in the stages that check against XGrammar; the rows of XGrammar itself are not counted
    steps = sum(r["steps"] for f in ("mask_json.jsonl", "mask_tags.jsonl", "mask_undispatched.jsonl", "mask_dispatched.jsonl",
                                     "mask_python.jsonl", "mask_naive.jsonl") for r in load(run, f)
                if not r["engine"].startswith("xgrammar"))
    if steps:
        num.add("verifiedMaskSteps", steps, text=f"{steps:,}".replace(",", "{,}"))
    threads = [r for r in load(run, "stream_threads.jsonl") if r["n_tools"] == 32 and r["mode"] == "dynamic"]
    for t, tname in ((1, "One"), (2, "Two"), (4, "Four"), (8, "Eight"), (16, "Sixteen")):
        m = stats(sel(threads, engine=f"xgrammar@max_threads={t}"), "warm_total_ms")[0]
        num.add(f"xgrThreads{tname}", m)
    # the naive engine in ms (its masks take hundreds of milliseconds)
    naive = load(run, "mask_naive.jsonl")
    for tk, tname in (("gpt2", "G"), ("llama3", "L")):
        m = stats(sel(naive, tokenizer=tk, tools="bfcl:multiple:32"), "mask_us_mean")[0]
        num.add(f"naive{tname}MeanMs", m / 1e3)
    # CUDA operations of one MiniTorch decode step, from the cProfile of scripts/profile_step.py
    path = os.path.join(run, "profile_step.txt")
    if os.path.exists(path):
        text = open(path).read()
        calls = [int(m.group(1)) for m in re.finditer(r"^\s*(\d+)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+ .*cuda_kernel_ops\.py:\d+"
                                                     r"\((?:ret|matrix_multiply|layernorm_fw|attn_softmax_fw)\)", text, re.M)]
        if calls:
            num.add("stepOps", sum(calls) / 3, 0)          # the profile covers three steps
        m = re.search(r"decode step: ([\d.]+) ms", text)
        if m:
            num.add("stepProfileMs", float(m.group(1)))
        m = re.search(r"q_proj\s+\(768x768\):\s+([\d.]+) ms", text)
        if m:
            num.add("stepQprojMs", float(m.group(1)), text=m.group(1))
        fwd = stats([r for r in load(run, "e2e_minitorch.jsonl") if r["engine"] == "none" and r["tools"] == "demo"
                     and r["format"] == "json" and r["apply"] == "numpy"], "forward_ms")[0]
        if calls and fwd == fwd:
            num.add("stepMsPerOp", fwd / (sum(calls) / 3), 2)
    # size of the code base that is described in the report
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    n_py = 0
    for d, _, files in os.walk(os.path.join(root, "toolgrammar")):
        for f in files:
            if f.endswith(".py"):
                n_py += sum(1 for _ in open(os.path.join(d, f), encoding="utf-8"))
    n_cpp = sum(1 for _ in open(os.path.join(root, "toolgrammar", "csrc", "core.cpp"), encoding="utf-8"))
    num.add("locPython", n_py, text=f"{n_py:,}".replace(",", "{,}"))
    num.add("locCpp", n_cpp, text=f"{n_cpp:,}".replace(",", "{,}"))
    # upstream XGrammar before / after our patch (recon/ab.sh output copied into the run)
    path = os.path.join(run, "xgrammar_upstream", "ab_gpt2_32.txt")
    if os.path.exists(path):
        build = None
        for line in open(path):
            m = re.match(r"=== (\w+)", line)
            if m:
                build = {"base": "Base", "fix": "Fix"}[m.group(1)]
                continue
            m = re.match(r"\s*(\d+) \|\s*([\d.]+) \[.*?\] \|\s*([\d.]+) \[", line)
            if m and build:
                t = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen"}[int(m.group(1))]
                num.add(f"ab{build}Cold{t}", float(m.group(2)))
                num.add(f"ab{build}Warm{t}", float(m.group(3)))
    tags = load(run, "mask_tags.jsonl")
    for eng, ename in (("toolgrammar_cpp", "Tg"), (XG1, "Xgr")):
        for tk, tname in (("gpt2", "G"), ("llama3", "L")):
            num.add(f"tags{ename}{tname}Compile", stats(sel(tags, engine=eng, tokenizer=tk, tools="bfcl:multiple:32"), "compile_ms")[0])


def gc_numbers(first_run, num):
    """Requests of the first evaluation run (collector not yet frozen) that contain a full collection."""
    ours = others = ours_slow = others_slow = 0
    sizes = []
    for name in sorted(os.listdir(first_run)):
        if not (name.startswith("stream_") and name.endswith((".jsonl", ".jsonl.gz"))):
            continue
        for r in load(first_run, name):
            t = np.array(r.get("req_total_ms") or [])[1:]
            if not len(t):
                continue
            slow = t[(t > 20) & (t > 10 * np.median(t))]
            if r["engine"].startswith(("toolgrammar_cpp", "cached_cpp")):     # the C++ engines; the Python
                ours, ours_slow = ours + len(t), ours_slow + len(slow)        # reference has slow requests of its own
                sizes += list(slow)
            elif r["engine"] in (XG1, "llguidance"):      # single-threaded: no thread-pool stalls to confuse with
                others, others_slow = others + len(t), others_slow + len(slow)
    num.add("gcOursRequests", ours, text=f"{ours:,}".replace(",", "{,}"))
    num.add("gcOursSlow", ours_slow, 0)
    num.add("gcOthersRequests", others, text=f"{others:,}".replace(",", "{,}"))
    num.add("gcOthersSlow", others_slow, 0)
    if sizes:
        num.add("gcPauseMin", min(sizes), 0)
        num.add("gcPauseMax", max(sizes), 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--out", default=None)
    p.add_argument("--show", action="store_true")
    p.add_argument("--first-run", default=None, help="results of the run before the collector was frozen")
    args = p.parse_args()
    out = args.out or os.path.join(args.run, "gen")
    os.makedirs(out, exist_ok=True)
    num = Numbers()
    for name, fn in (("mask", table_mask), ("stream", table_stream), ("ablation", table_ablation),
                     ("memory", table_memory), ("e2e", table_e2e)):
        tex, text = fn(args.run, num)
        with open(os.path.join(out, f"tab_{name}.tex"), "w") as f:
            f.write(tex + "\n")
        if args.show:
            print(f"== {name}")
            print("\n".join(text))
    extra_numbers(args.run, num)
    if args.first_run:
        gc_numbers(args.first_run, num)
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        f.write(num.tex())
    print(f"wrote {len(num.items)} numbers and 5 tables to {out}")


if __name__ == "__main__":
    main()
