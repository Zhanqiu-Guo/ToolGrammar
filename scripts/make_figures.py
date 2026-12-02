"""Figures of the final report and poster, drawn from one results directory.

    python scripts/make_figures.py results/<run> --out reports/final/figs

Every figure reads the jsonl files written by ``scripts/run_final.sh``; a figure whose input is
missing is skipped. Engines keep the same color, marker and line style in every figure.
"""
import _bootstrap  # noqa: F401
import argparse
import glob
import json
import os
import re
import subprocess
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Categorical palette: the Okabe-Ito colours, which stay apart under colour-vision deficiency, plus a
# violet for the seventh segment of the stacked bars and a dark gray. For every chart, each pair of series
# in it (not only neighbours, because lines cross) was checked under simulated protanopia, deuteranopia and
# tritanopia. Two colours are light on white, so every line also has its own marker and line style.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, SKY, VIOLET, DARK = (
    "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#6250d6", "#52514e")
INK, MUTED, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#d9d8d2", "#b5b4ae"

# engine spec -> (label, color, marker, line style); identity never depends on the figure. A colour names
# the software: blue is ToolGrammar, and the variants that only drop laziness are a lighter blue with their
# own line style.
STYLE = {
    "toolgrammar_cpp": ("ToolGrammar", BLUE, "o", "-"),
    "toolgrammar_cpp@lazy_tools=false": ("ToolGrammar, eager grammars", SKY, "v", "--"),
    "toolgrammar_cpp_eager": ("ToolGrammar, no JIT", SKY, "^", ":"),
    "cached_cpp": ("Stage 2 (no sharing)", YELLOW, "s", "-."),
    "xgrammar": ("XGrammar 0.2.8", ORANGE, "D", "-"),
    "llguidance": ("llguidance", AQUA, "P", "-"),
    "llguidance@forcing=false": ("llguidance, full masks", AQUA, "P", "--"),
    "outlines": ("Outlines", DARK, "X", "--"),
    "lmfe": ("lm-format-enforcer", MAGENTA, "*", ":"),
}
XGR_VARIANTS = ("xgrammar", "xgrammar@max_threads=1", "xgrammar@max_threads=2", "xgrammar@max_threads=4")


def setup_style():
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "DejaVu Sans",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.3, "lines.markersize": 4, "legend.frameon": False,
        "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def load(run, name):
    path = os.path.join(run, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip() and not line.startswith('{"env"')]


def mean_by(rows, keys, metric):
    """{key tuple: (mean, std, n)} of ``metric`` over rows grouped by ``keys``."""
    groups = defaultdict(list)
    for r in rows:
        v = r.get(metric)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            groups[tuple(r.get(k) for k in keys)].append(v)
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) for k, v in groups.items()}


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".pdf"))


def log_ticks(ax, axis, values):
    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"set_{axis}ticks")(values)
    getattr(ax, f"set_{axis}ticklabels")([f"{v:g}" for v in values])
    getattr(ax, f"{axis}axis").set_minor_locator(matplotlib.ticker.NullLocator())


# ------------------------------------------------------------------ request streams vs. number of tools
def bfcl_window_median(rows, eng, window):
    """Median over a sliding window of requests, then the mean over the shuffled orders."""
    runs = [np.asarray(r["req_total_ms"]) for r in rows if r["engine"] == eng]
    if not runs:
        return None
    n = min(len(x) for x in runs)
    return np.mean([[np.median(x[max(0, i - window + 1):i + 1]) for i in range(n)] for x in runs], axis=0)


STREAM_TITLES = {"static": "Static tool set", "dynamic": "Dynamic tool sets", "disjoint": "Disjoint tool sets",
                 "bfcl": "BFCL stream"}


def fig_stream_scaling(run, out, metric="warm_total_ms", window=50, name="stream_scaling", figsize=(7.0, 1.95),
                       titles=STREAM_TITLES, labels=None):
    rows = [r for r in load(run, "stream_main.jsonl") if r["tokenizer"] == "gpt2"]
    if not rows:
        return
    agg = mean_by(rows, ("mode", "engine", "n_tools"), metric)
    ns = sorted({k[2] for k in agg})
    series = ["llguidance", "xgrammar", "cached_cpp", "toolgrammar_cpp@lazy_tools=false", "toolgrammar_cpp"]
    bfcl = [r for r in load(run, "stream_bfcl.jsonl") if r["tokenizer"] == "gpt2" and r["mode"] == "native"]
    fig, axes = plt.subplots(1, 4 if bfcl else 3, figsize=figsize, sharey=True)
    for ax, mode in zip(axes, ("static", "dynamic", "disjoint")):
        for eng in series:
            label, color, marker, ls = STYLE[eng]
            label = (labels or {}).get(eng, label)
            if eng == "xgrammar":       # XGrammar at its best thread count, per point
                ys = [min((agg[(mode, v, n)][0] for v in XGR_VARIANTS if (mode, v, n) in agg), default=np.nan) for n in ns]
                label = "XGrammar 0.2.8 (best thread count)"
            else:
                ys = [agg.get((mode, eng, n), (np.nan,))[0] for n in ns]
            ax.plot(ns, ys, color=color, marker=marker, linestyle=ls, label=label, markeredgecolor="white",
                    markeredgewidth=0.5)
        ax.set_title(titles[mode], loc="left")
        ax.set_xlabel("Tools per request")
        log_ticks(ax, "x", ns)
        ax.set_yscale("log")
    if bfcl:                            # the long stream of real tool sets, on the same time axis
        ax = axes[3]
        for eng in series:
            med = bfcl_window_median(bfcl, "xgrammar@max_threads=1" if eng == "xgrammar" else eng, window)
            if med is None:
                continue
            _, color, _, ls = STYLE[eng]
            ax.plot(np.arange(1, len(med) + 1), med, color=color, linestyle=ls)
        ax.set_title(titles["bfcl"], loc="left")
        ax.set_xlabel("Request number")
    axes[0].set_ylabel("Grammar time per request (ms)")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.09), columnspacing=1.2,
               handlelength=2.4)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, name)


# ------------------------------------------------------------------ per-step mask latency distribution
def fig_mask_latency(run, out, tools="bfcl:multiple:32"):
    rows = [r for r in load(run, "mask_json.jsonl") + load(run, "mask_external.jsonl")
            if r.get("tools") == tools and r.get("mask_us_pcts") and r.get("status", "ok") == "ok"]
    if not rows:
        return
    series = ["outlines", "llguidance", "llguidance@forcing=false", "xgrammar@max_threads=1", "toolgrammar_cpp_eager",
              "toolgrammar_cpp"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
    pct = np.arange(101)
    for ax, tk, title in zip(axes, ("gpt2", "llama3"), ("GPT-2 vocabulary (50K tokens)", "Llama-3 vocabulary (128K tokens)")):
        for eng in series:
            curves = [r["mask_us_pcts"] for r in rows if r["engine"] == eng and r["tokenizer"] == tk]
            if not curves:
                continue
            label, color, marker, ls = STYLE["xgrammar" if eng.startswith("xgrammar") else eng]
            if eng.startswith("xgrammar"):
                label = "XGrammar 0.2.8"
            ax.plot(np.mean(curves, axis=0)[1:100], pct[1:100], color=color, linestyle=ls, label=label)
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Time of one mask (µs)")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_yticks([1, 25, 50, 75, 99])
    axes[0].set_ylabel("Percentile of decoding steps")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.09), columnspacing=1.2,
               handlelength=2.4)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "mask_latency")


def fig_mask_latency_poster(run, out, tools="bfcl:multiple:32", tk="gpt2", name="poster_mask_latency", figsize=(3.5, 2.3),
                            labels=None, legend_below=False):
    """One-panel version of the latency distribution, for a poster column or a report column."""
    rows = [r for r in load(run, "mask_json.jsonl") + load(run, "mask_external.jsonl")
            if r.get("tools") == tools and r.get("mask_us_pcts") and r.get("status", "ok") == "ok" and r["tokenizer"] == tk]
    if not rows:
        return
    series = ["outlines", "llguidance", "xgrammar@max_threads=1", "toolgrammar_cpp_eager", "toolgrammar_cpp"]
    fig, ax = plt.subplots(figsize=figsize)
    pct = np.arange(101)
    for eng in series:
        curves = [r["mask_us_pcts"] for r in rows if r["engine"] == eng]
        if not curves:
            continue
        label, color, _, ls = STYLE["xgrammar" if eng.startswith("xgrammar") else eng]
        ax.plot(np.mean(curves, axis=0)[1:100], pct[1:100], color=color, linestyle=ls, label=(labels or {}).get(eng, label))
    ax.set_xscale("log")
    ax.set_xlabel("Time of one mask (µs), GPT-2 vocabulary")
    ax.set_ylabel("Percentile of decoding steps")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks([1, 25, 50, 75, 99])
    handles, names = ax.get_legend_handles_labels()
    if legend_below:                    # under the axes, so that the legend covers neither a curve nor a grid line
        fig.tight_layout()
        fig.legend(handles[::-1], names[::-1], loc="upper center", ncol=3, bbox_to_anchor=(0.54, 0.02), columnspacing=1.2,
                   handlelength=2.0)
    else:
        ax.legend(handles[::-1], names[::-1], loc="lower right")
    save(fig, out, name)


# ------------------------------------------------------------------ where compile time goes, before / after
PHASES = [("schema_ms", "Schema compiler (Python)", ORANGE), ("follow_ms", "FIRST/FOLLOW (Python)", YELLOW),
          ("sync_ms", "Rule sync", MAGENTA), ("classify_ms", "Classification at compile time (C++)", BLUE),
          ("jit_classify_ms", "Classification inside masks (C++)", AQUA), ("lazy_ms", "Lazy grammar build", SKY),
          ("rest_ms", "Mask lookups", VIOLET)]


def fig_compile_breakdown(run, out, n_tools=32):
    after = [r for r in load(run, "profile.jsonl") if r["n_tools"] == n_tools and r["tokenizer"] == "gpt2"]
    before = [r for r in load(run, "before_profile.jsonl") if r["n_tools"] == n_tools and r["tokenizer"] == "gpt2"]
    if not after:
        return
    configs = [("Mid-term engine", before, "toolgrammar_cpp"),
               ("+ tool cache, integer FOLLOW,\nfirst-byte filter", after, "toolgrammar_cpp@lazy_tools=false"),
               ("+ lazy tool grammars", after, "toolgrammar_cpp")]
    scenarios = [("Cold request", "static", "cold"), ("Warm, tools recur", "dynamic", "warm"),
                 ("Warm, every tool new", "disjoint", "warm")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.6), sharey=True)
    for ax, (title, mode, part) in zip(axes, scenarios):
        for y, (label, rows, eng) in enumerate(configs[::-1]):
            sel = [r[part] for r in rows if r["engine"] == eng and r["mode"] == mode and part in r]
            if not sel:
                continue
            m = {k: float(np.mean([s.get(k, 0.0) for s in sel])) for k in sel[0]}
            m["rest_ms"] = max(m["total_ms"] - sum(m.get(k, 0.0) for k, _, _ in PHASES[:-1]), 0.0)
            left = 0.0
            for key, name, color in PHASES:
                w = m.get(key, 0.0)
                ax.barh(y, w, left=left, height=0.62, color=color, edgecolor="white", linewidth=0.8,
                        label=name if y == 0 else None)
                left += w
            ax.text(left, y, f" {m['total_ms']:.1f} ms", va="center", ha="left", color=INK, fontsize=6.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Grammar time per request (ms)")
        ax.set_yticks(range(len(configs)))
        ax.set_yticklabels([c[0] for c in configs[::-1]])
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.22)
    handles, labels = axes[-1].get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    order = [name for _, name, _ in PHASES if name in seen]
    fig.legend([seen[n] for n in order], order, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.2), columnspacing=1.2,
               handlelength=1.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "compile_breakdown")


# ------------------------------------------------------------------ XGrammar compile threads (upstream A/B)
def parse_ab(path):
    """{build: {threads: (cold median, warm median)}} from recon/ab.sh output."""
    out, build = {}, None
    for line in open(path):
        m = re.match(r"=== (\w+)", line)
        if m:
            build = m.group(1)
            out[build] = {}
            continue
        m = re.match(r"\s*(\d+) \|\s*([\d.]+) \[.*?\] \|\s*([\d.]+) \[", line)
        if m and build:
            out[build][int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return out


def fig_xgr_threads(run, out, name="xgr_threads", figsize=(3.35, 1.7), titles=("Cold compile", "Warm compile")):
    path = os.path.join(run, "xgrammar_upstream", "ab_gpt2_32.txt")
    if not os.path.exists(path):
        return
    data = parse_ab(path)
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for ax, col, title in zip(axes, (0, 1), titles):
        for build, label, color, marker in (("base", "XGrammar main", ORANGE, "D"), ("fix", "with our patch", BLUE, "o")):
            ts = sorted(data.get(build, {}))
            ax.plot(ts, [data[build][t][col] for t in ts], color=color, marker=marker, markeredgecolor="white",
                    markeredgewidth=0.5, label=label)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Compile threads")
        log_ticks(ax, "x", [1, 2, 4, 8, 16])
        log_ticks(ax, "y", [10, 20, 50, 100])
    axes[0].set_ylabel("Compile time (ms)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1), handlelength=2.4)
    fig.tight_layout(w_pad=0.5)
    save(fig, out, name)


# ------------------------------------------------------------------ grammar time inside a decode step
def fig_e2e_step(run, out):
    panels = [("hf", "PyTorch GPT-2"), ("minitorch", "MiniTorch GPT-2")]
    data = {m: [r for r in load(run, f"e2e_{m}.jsonl") if r["tools"] == "demo" and r["format"] == "json"
                and r["grammar"] == "dispatched"] for m, _ in panels}
    if not any(data.values()):
        return
    bars = [("XGrammar, NumPy apply", "xgrammar@max_threads=1", "numpy", False),
            ("ToolGrammar, NumPy apply", "toolgrammar_cpp", "numpy", False),
            ("ToolGrammar, C++ apply", "toolgrammar_cpp", "cpp", False),
            ("ToolGrammar, masked argmax", "toolgrammar_cpp", "argmax", False),
            ("ToolGrammar, argmax and overlap", "toolgrammar_cpp", "argmax", True)]
    parts = [("fill", "Mask fill", BLUE), ("apply_ms", "Mask application", ORANGE), ("accept_ms", "Accept token", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.75), sharey=True)
    for ax, (model, title) in zip(axes, panels):
        rows = data[model]
        fwd = [r["forward_ms"] for r in rows if r["engine"] == "none"]
        for y, (label, eng, apply, overlap) in enumerate(bars[::-1]):
            sel = [r for r in rows if r["engine"] == eng and r["apply"] == apply and r["overlap"] == overlap]
            if not sel:
                continue
            left = 0.0
            for key, name, color in parts:
                k = ("fill_wait_ms" if overlap else "fill_ms") if key == "fill" else key
                v = float(np.mean([r[k] for r in sel])) * 1e3
                ax.barh(y, v, left=left, height=0.62, color=color, edgecolor="white", linewidth=0.8,
                        label=name if y == len(bars) - 1 else None)
                left += v
            ax.text(left, y, f" {left:.0f}", ha="left", va="center", color=INK, fontsize=6.8)
        step = f", forward pass {np.mean(fwd):.1f} ms per step" if fwd else ""
        ax.set_title(title + step, loc="left")
        ax.set_yticks(range(len(bars)))
        ax.set_yticklabels([b[0] for b in bars[::-1]])
        ax.set_xlabel("Grammar time per decoding step (µs)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), handlelength=1.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "e2e_step")


# ------------------------------------------------------------------ a long stream of real tool sets
def fig_bfcl_stream(run, out, window=50):
    rows = [r for r in load(run, "stream_bfcl.jsonl") if r["tokenizer"] == "gpt2" and r["mode"] == "native"]
    if not rows:
        return
    series = ["xgrammar@max_threads=1", "llguidance", "toolgrammar_cpp@lazy_tools=false", "toolgrammar_cpp"]
    fig, ax = plt.subplots(figsize=(3.35, 1.75))
    for eng in series:
        med = bfcl_window_median(rows, eng, window)
        if med is None:
            continue
        label, color, _, ls = STYLE["xgrammar" if eng.startswith("xgrammar") else eng]
        ax.plot(np.arange(1, len(med) + 1), med, color=color, linestyle=ls, label=label)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Request number in the BFCL stream")
    ax.set_ylabel(f"Grammar time per request (ms),\nmedian of the last {window}")
    ax.legend(loc="upper right", ncol=1)
    save(fig, out, "bfcl_stream")


# ------------------------------------------------------------------ poster figures (36 x 42 in, portrait)
# The poster includes its figures at three times their size here, so 7.5 pt text prints at about 22 pt.
POSTER_TITLES = {"static": "Same tools in every request", "dynamic": "Tools change between requests",
                 "disjoint": "Every tool is new", "bfcl": "BFCL stream, median of last 50"}
# a visitor has not read the report, so the variants are named by what they lack
POSTER_LABELS = {"toolgrammar_cpp@lazy_tools=false": "ToolGrammar, no lazy grammars",
                 "toolgrammar_cpp_eager": "ToolGrammar, all masks precomputed",
                 "cached_cpp": "ToolGrammar, no reuse across requests"}
# the rows of the ablation table that remove exactly one mechanism and change the warm request
POSTER_ABLATION = [("ToolGrammar", "toolgrammar_cpp"),
                   ("no lazy grammars", "toolgrammar_cpp@lazy_tools=false"),
                   ("no FOLLOW widening", "toolgrammar_cpp@widen_follow=false"),
                   ("no per-tool cache", "toolgrammar_cpp@tool_cache_size=0")]


def poster_style():
    """The poster text is set in Fira Sans. Its figures use the same family when TeX Live provides it. The
    font is embedded as Type 3, because matplotlib cannot embed an OpenType CFF font as Type 42."""
    try:
        path = subprocess.run(["kpsewhich", "FiraSans-Regular.otf"], capture_output=True, text=True).stdout.strip()
    except OSError:
        path = ""
    if not path:
        return
    for font in glob.glob(os.path.join(os.path.dirname(path), "FiraSans-*.otf")):
        matplotlib.font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": "Fira Sans", "pdf.fonttype": 3})


def fig_ablation_poster(run, out, n_tools=32, overlap="medium", name="poster_ablation", figsize=(3.5, 1.8)):
    """Grammar time per request with one mechanism removed at a time (the rows of the ablation table)."""
    rows = [r for r in load(run, "stream_ablation.jsonl") if r["n_tools"] == n_tools and r["overlap"] == overlap]
    if not rows:
        return
    agg = mean_by(rows, ("mode", "engine"), "warm_total_ms")
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True, sharex=True)
    for ax, mode in zip(axes, ("dynamic", "disjoint")):
        for y, (_, eng) in enumerate(POSTER_ABLATION[::-1]):
            v = agg[(mode, eng)][0]
            ax.barh(y, v, height=0.64, color=BLUE if eng == "toolgrammar_cpp" else NEUTRAL)
            ax.text(v, y, f" {v:.2f}" if v < 10 else f" {v:.1f}", va="center", ha="left", color=INK, fontsize=6.8)
        ax.set_title(POSTER_TITLES[mode].replace(" between requests", ""), loc="left")
        ax.set_xlabel("Grammar time (ms)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(POSTER_ABLATION)))
    axes[0].set_yticklabels([label for label, _ in POSTER_ABLATION[::-1]])
    axes[0].get_yticklabels()[-1].set_fontweight("semibold")
    axes[0].set_xlim(0, axes[0].get_xlim()[1] * 1.25)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, name)


def poster_figures(run, out):
    poster_style()
    fig_stream_scaling(run, out, name="poster_stream", figsize=(8.4, 2.7), titles=POSTER_TITLES, labels=POSTER_LABELS)
    fig_ablation_poster(run, out)
    fig_mask_latency_poster(run, out, name="poster_mask_latency", figsize=(3.5, 1.75), labels=POSTER_LABELS, legend_below=True)
    fig_xgr_threads(run, out, name="poster_xgr_threads", figsize=(3.5, 1.85),
                    titles=("Cold compile (cache off)", "Warm compile (cache on)"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", help="results directory written by scripts/run_final.sh")
    p.add_argument("--out", default=None, help="output directory (default: <run>/figs)")
    args = p.parse_args()
    out = args.out or os.path.join(args.run, "figs")
    setup_style()
    for fig in (fig_stream_scaling, fig_mask_latency, fig_compile_breakdown, fig_xgr_threads, fig_e2e_step,
                fig_bfcl_stream):
        fig(args.run, out)
    fig_mask_latency_poster(args.run, out, name="mask_latency_col", figsize=(3.35, 1.8))
    poster_figures(args.run, out)       # last: it changes the font


if __name__ == "__main__":
    main()
