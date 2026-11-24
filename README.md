# ToolGrammar

Grammar-constrained decoding for schema-valid tool calling in **MiniTorch**
(11-868 LLM Systems course project, Fall 2026 — Boyao Wang, Zhanqiu Guo).

At every decoding step the grammar engine computes a validity mask
`m_t(v) ∈ {0,1}` over the vocabulary from the parser state and applies it to the
logits before sampling, so only tokens that keep the output a valid tool call
(`{"name": ..., "arguments": {...}}` that conforms to the tool's JSON Schema) can be emitted. We
reimplement the core mechanisms of
[XGrammar](https://arxiv.org/abs/2411.15100) (adaptive token-mask cache) and
[XGrammar 2](https://arxiv.org/abs/2601.04426) (TagDispatch, lazy and cross-schema
compilation) on top of a MiniTorch GPT-2. We compare against the
[official implementation](https://github.com/mlc-ai/xgrammar).

## Status (2026-11-24)

| Component | State |
|---|---|
| MiniTorch GPT-2 124M (pretrained, KV cache, CPU/CUDA/fused), matches HF | ✅ done |
| Decode loop with grammar hook + per-phase timing | ✅ done |
| Workloads (demo, BFCL, synthetic), validator, replay and benchmark harness | ✅ done |
| Official XGrammar baseline behind our interface | ✅ done ([baseline results](results/2026-10-21_xgrammar_baseline/README.md)) |
| **Stage 1** JSON-Schema compiler + naive matcher (`naive`) | ✅ done, bit-identical to XGrammar (`tests/test_engine_conformance.py`, `tests/test_json_schema.py`) |
| **Stage 2** adaptive token-mask cache + context expansion (`cached`) | ✅ done, bit-identical ([results](results/2026-10-21_stage2_cached/README.md)) |
| **Stage 3** cross-schema/request sharing, per-tool JIT, TagDispatch (`toolgrammar`) | ✅ done, bit-identical in JSON and tag mode ([results](results/2026-10-21_stage3_toolgrammar/README.md)) |
| C++ core (`cached_cpp`, `toolgrammar_cpp`): parser, classification, mask store, matcher | ✅ done, bit-identical to Python and XGrammar ([results](results/2026-10-21_cpp_port/README.md)) |
| MiniTorch inference performance (memory pool, resident weights) | ✅ decode step 1,509 → 171 ms ([details](docs/CHANGES.md#4-minitorch-inference-performance-decode-step-1509-ms--171-ms-on-a-v100)) |

| Final phase: per-tool compile cache, integer FOLLOW sets, first-byte filter, string prewarm, lazy per-tool argument grammars | ✅ done, bit-identical ([what changed and why](docs/CHANGES.md#11-final-evaluation-like-for-like-baselines-decode-loop-integration-instrumentation-2026-11-24)) |
| Decode loop: mask applied in C++, masked argmax, mask computed during the forward pass | ✅ done |
| Other engines behind the same interface (`llguidance`, `outlines`, `lmfe`) and XGrammar thread / JIT options | ✅ done |
| Final evaluation on one workstation, tables and figures generated from the raw rows | ✅ done ([results](results/2026-11-24_final/README.md), [report](reports/final/main.pdf), [poster](reports/final/poster.pdf)) |

Stages 1–3 (`naive`, `cached`, `toolgrammar`) are implemented and bit-identical to
XGrammar, in Python (reference) and C++ (`*_cpp` engines). Every change relative to hw4 is listed in
[docs/CHANGES.md](docs/CHANGES.md). Review of 2026-10-29 (report corrections, fixes, open
items): [docs/HANDOFF.md](docs/HANDOFF.md). The numbers of the final report come from
`scripts/run_final.sh`; the mid-term numbers in the older result directories were measured on a
different machine and are not comparable with them.

---

## Repository layout

```
toolgrammar/
├── minitorch/                 # MiniTorch from hw4: tensors, autodiff, numba CPU ops,
│   ├── cuda_kernel_ops.py     #   CUDA ops + fused softmax/layernorm kernels (hw4)
│   └── ...                    #   (training-only pieces removed, see "Changes from hw4")
├── src/                       # CUDA sources: combine.cu, softmax_kernel.cu, layernorm_kernel.cu
├── compile_cuda.sh            # builds minitorch/cuda_kernels/*.so (run on a GPU node)
├── compile_core.sh            # builds the ToolGrammar C++ core toolgrammar/_core*.so (any node)
│
├── toolgrammar/
│   ├── model/
│   │   ├── gpt2.py            # inference-only GPT-2 on MiniTorch (KV cache, last-position lm_head)
│   │   ├── weights.py         # HF safetensors -> MiniTorch; make_backend("cpu"|"cuda")
│   │   └── hf_reference.py    # PyTorch/HF GPT-2, same interface (parity checks, XGrammar baseline)
│   ├── csrc/core.cpp          # C++ core: parser, trie classification, mask store, matcher (pybind11)
│   ├── grammar/
│   │   ├── base.py            # GrammarEngine / GrammarMatcher interfaces  <- all engines implement
│   │   ├── bitmask.py         # packed int32 token bitmask (XGrammar-compatible layout)
│   │   ├── tokenizer_info.py  # vocab -> raw bytes (byte-level BPE), special/stop tokens
│   │   ├── xgrammar_backend.py# official XGrammar behind our interface (baseline + oracle)
│   │   ├── external_backends.py# llguidance / outlines-core / lm-format-enforcer behind our interface (baselines)
│   │   ├── ir.py              # [Stage 1] grammar IR (Lit / CharClass / Ref, right-recursive repetition)
│   │   ├── json_schema.py     # [Stage 1] JSON Schema subset -> grammar IR (same language as XGrammar)
│   │   ├── parser.py          # [Stage 1] byte-level nondeterministic PDA, UTF-8 validation like XGrammar
│   │   ├── naive.py           # [Stage 1] vocabulary-wide per-token matching
│   │   ├── vocab_trie.py      # [Stage 2] byte trie of the vocabulary (DFS-numbered subtrees)
│   │   ├── cached.py          # [Stage 2] adaptive token-mask cache + context expansion
│   │   ├── structural_tag.py  # [Stage 3] free text + <function=NAME>{...}</function> (TagDispatch)
│   │   ├── dispatch.py        # [Stage 3] ToolGrammarEngine: shared store, whole-grammar LRU, per-tool JIT
│   │   └── cpp.py             # C++-backed engines cached_cpp / toolgrammar_cpp (grammar sync, matcher)
│   ├── decoding/
│   │   ├── generate.py        # decode loop: forward -> fill mask -> apply -> sample -> accept (timed)
│   │   └── sampling.py        # greedy / temperature / top-k
│   ├── workloads/
│   │   ├── tool_call.py       # tools -> tool-call schema; BFCL schema normalization
│   │   ├── bfcl.py            # BFCL v3 loader (HF dataset)
│   │   ├── synthetic.py       # tool sets with #tools / complexity / overlap knobs
│   │   ├── instances.py       # random valid instances -> replay traces
│   │   └── prompts.py         # few-shot prompt for base GPT-2
│   └── eval/
│       ├── validate.py        # independent check with `jsonschema`
│       └── replay.py          # model-free trace replay: mask latency + bit-exact diff vs. reference
├── data/tools/demo_tools.json # weather / search / calendar / email tools (overlapping fragments)
├── scripts/
│   ├── generate.py            # one constrained generation, prints output + timings
│   ├── bench_mask.py          # engine microbenchmark (GPT-2 50K / Llama-3 128K tokenizers)
│   ├── bench_e2e.py           # end-to-end GPT-2 throughput, overhead, valid rate
│   ├── profile_step.py        # cProfile of one MiniTorch decode step + per-layer timings
│   └── slurm/                 # PSC Bridges-2 job scripts (env.sh, test_gpu.sh, bench.sh)
├── results/                   # dated benchmark runs (raw jsonl + README per run)
└── tests/
    ├── test_gpt2.py               # MiniTorch vs HF logits (CPU, CUDA, fused), KV-cache consistency
    ├── test_generate.py           # constrained outputs validate; greedy == HF greedy
    ├── test_engine_conformance.py # every engine vs. XGrammar, bit-exact masks (auto-enabled per stage)
    ├── test_tokenizer_info.py     # decoded vocab == XGrammar's (GPT-2, Llama-3)
    ├── test_bitmask.py, test_workloads.py
    └── minitorch/                 # hw4 MiniTorch regression tests (CUDA ones run on GPU nodes)
```

### Data flow of one decoding step

```
           ┌──────────── GPU (MiniTorch CUDA ops) ────────────┐   ┌──────────── CPU ─────────────┐
token_t ─▶ │ GPT2.forward(token_t, KVCache) ─▶ logits_t (V,)  │ ─▶│ apply_bitmask_inplace        │
           └──────────────────────────────────────────────────┘   │   ▲                          │
                                                                  │ matcher.fill_next_token_bitmask
                                                                  │ sampler ─▶ token_{t+1}       │
                                                                  │ matcher.accept_token(token)  │
                                                                  └──────────────────────────────┘
```

`generate()` times each phase separately (`forward_s`, `mask_fill_s`,
`mask_apply_s`, `sample_s`, `accept_s`). This lets us report grammar overhead
relative to the model forward pass.

### Engine interface (what Stages 1–3 implement)

```python
class GrammarEngine:                      # one per tokenizer; owns compilation caches
    def compile_json_schema(self, schema) -> CompiledGrammar
    def compile_tool_calls(self, tools)   -> CompiledGrammar   # default: static anyOf schema
    def matcher(self, compiled)           -> GrammarMatcher
    def stats(self) -> dict                                    # cache hits, memory, ...

class GrammarMatcher:                     # one per request; holds the parser state
    def fill_next_token_bitmask(self, bitmask: np.ndarray)    # int32[ceil(V/32)]
    def accept_token(self, token_id) -> bool
    def is_terminated(self) -> bool
```

Engines are registered in `toolgrammar/grammar/__init__.py::ENGINES`
(`xgrammar`, `naive`, `cached`, `toolgrammar`, ...) and selected with `--engine` or
`--engines` in every script. The bitmask uses XGrammar's layout: bit `i % 32` of
word `i // 32` means token `i` is allowed. So
`tests/test_engine_conformance.py` can compare our masks to the official ones
bit for bit, at every step of random valid traces. An engine that still raises
`NotImplementedError` is skipped; once a stage is implemented, its conformance
tests run automatically.

Three other constrained-decoding engines are wrapped as baselines for the mask
microbenchmark (`toolgrammar/grammar/external_backends.py`, optional packages):
`llguidance`, `outlines` (outlines-core) and `lmfe` (lm-format-enforcer). They
generate their own JSON language (whitespace, escapes, number rules), so their
masks are never diffed against XGrammar (`EXTERNAL_ENGINES`); instead
`tests/test_external_backends.py` checks that replayed valid calls are accepted
token by token. Options: `llguidance@forcing=false` (full masks instead of
forced canonical tokens), `llguidance@fresh=true` (a new matcher per request).

---

## Changes from hw4

| | hw4 | here |
|---|---|---|
| Model | `DecoderLM`: 4 fixed layers, FFN 256, trained from scratch | `toolgrammar/model/gpt2.py`: any GPT-2 config (124M: 12L/12H/768/3072), **pretrained HF weights** |
| Weights | `Parameter`s (autograd graph built every op) | plain tensors, no autograd graph during inference |
| Decoding | argmax over full re-forward each step (hw3 `generate`) | **KV cache**, `lm_head` on the last position only, grammar hook, per-phase timing |
| Embedding | `one_hot @ W` (a T×50257 matmul) | host-side gather |
| CPU backend | `FastOps.matrix_multiply` only handled 3-D | 4-D batched matmul (attention) fixed |
| Backends | fused-op attributes required on every backend | optional, so `FastOps` (CPU) works as a backend |
| Kernels | `.so` paths relative to the CWD | resolved relative to the package |
| Removed | — | machine-translation training script, datasets, tokenizer training, `fast_conv`, `DecoderLM`, training logs/workdirs |

MiniTorch keeps tensor storage in host numpy arrays, and each CUDA op copies to
and from the device. The KV cache is therefore stored as numpy and concatenated
on the host, which adds no extra transfers. Note that the fused hw4 layernorm
kernel hard-codes `eps = 1e-8`, while GPT-2 uses `1e-5`. The difference is
negligible and covered by the parity tests' tolerance.

---

## Setup

On PSC Bridges-2 we reuse the course venv (Python 3.12, torch 2.9.1 + cu128):

```bash
source ~/11868/llmsys_hw3/.venv/bin/activate     # or: python -m venv .venv && pip install -r requirements.txt
pip install xgrammar==0.2.8 jsonschema           # if not present
# optional: other constrained-decoding engines as baselines for scripts/bench_mask.py
pip install --no-deps llguidance==1.9.1 outlines-core==0.2.14 lm-format-enforcer==0.11.3 interegular==0.3.3
```

GPU node (V100):

```bash
interact -p GPU-shared --gres=gpu:v100-32:1 -t 1:00:00
source scripts/slurm/env.sh                       # module load cuda/12.4.0 + venv
./compile_cuda.sh                                 # builds minitorch/cuda_kernels/*.so
./compile_core.sh                                 # builds the C++ grammar core (needs pybind11)
```

Weights (`gpt2`), tokenizers (`gpt2`, `NousResearch/Meta-Llama-3-8B-Instruct`,
an ungated copy of the Llama-3 tokenizer) and BFCL are downloaded from the
Hugging Face Hub on first use.

## Usage

```bash
# one constrained tool call with the MiniTorch GPT-2 on GPU
python scripts/generate.py --engine xgrammar --query "What's the weather in Pittsburgh in celsius?"
python scripts/generate.py --engine none                     # unconstrained, for comparison
python scripts/generate.py --model hf --device cpu           # PyTorch reference model

# Stage 3 request stream: compile / time-to-first-mask over static or dynamic tool sets
python scripts/bench_compile.py --n-tools 1 4 16 32 --overlap low high --mode static dynamic

# engine microbenchmark (no model): compile time + per-step mask latency (--format json|tags)
python scripts/bench_mask.py --engines xgrammar --tokenizers gpt2 llama3 \
    --tools demo synthetic:16:nested:high bfcl:multiple:32 --out results/mask.jsonl
# ... with bit-exact differential checking against official XGrammar
python scripts/bench_mask.py --engines cached --check-against xgrammar
# ... against other engines (own JSON language: no --check-against, rejected valid traces are counted);
# --compile-timeout runs every cell in its own process and records status=timeout / oom / error
python scripts/bench_mask.py --engines cached_cpp xgrammar@max_threads=1 llguidance outlines lmfe \
    --tools demo bfcl:multiple:32 --compile-timeout 120

# end-to-end: throughput, overhead vs. unconstrained, schema-valid rate
python scripts/bench_e2e.py --engines none xgrammar --tools demo --n 8
python scripts/bench_e2e.py --engines none xgrammar --tools bfcl:multiple --bfcl-queries --n 20

# engine options are part of the engine name: name@key=value,...
python scripts/bench_compile.py --engines toolgrammar_cpp toolgrammar_cpp@lazy_tools=false \
    xgrammar@max_threads=1 llguidance --n-tools 32 --mode static dynamic disjoint

# the whole final evaluation (resumable; stages are listed at the top of the script), then the
# tables, numbers and figures of the report from its raw rows
OUT=results/<run> scripts/run_final.sh
python scripts/make_tables.py results/<run> --out reports/final/gen --show
python scripts/make_figures.py results/<run> --out reports/final/figs

# batch jobs
mkdir -p logs && sbatch scripts/slurm/test_gpu.sh      # full test suite on a V100
mkdir -p logs && sbatch scripts/slurm/bench.sh         # benchmark sweep -> results/*.jsonl
```

Tool-set specs (`--tools`): `demo`, `bfcl:<category>[:<n>]`,
`synthetic:<n_tools>[:<simple|nested|enum>[:<low|medium|high>]]`.

## Tests

```bash
python -m pytest -m "not slow"       # CPU, ~minutes: bitmask, tokenizer, workloads, engine conformance, generation (HF)
python -m pytest                     # + MiniTorch GPT-2 on CPU (numba): parity vs HF, greedy == HF
sbatch scripts/slurm/test_gpu.sh     # + CUDA / fused-kernel parity and hw4 MiniTorch CUDA tests
```

Tests that need `xgrammar`, the C++ core (`./compile_core.sh`) or the CUDA kernels
(`./compile_cuda.sh`) are skipped when those are missing; add `-rs` to list the skips.

---

## Implementation plan

### Stage 1 — baseline compiler + naive matcher (Oct 5 – Oct 18) · Boyao
- `grammar/json_schema.py`: compile the schema subset (primitives, `enum`/`const`,
  `required`, nested objects, arrays, string escaping, `anyOf`) into a grammar IR.
  Format output like XGrammar's `any_whitespace=False` so masks can be diffed.
- A byte-level pushdown automaton / parser state with copy (or rollback) support.
- `grammar/naive.py`: for each step, run **every** token's bytes through a copy of
  the state. Allow stop tokens only when the grammar can terminate.
- Done when: `test_engine_conformance.py[naive-*]` passes (bit-exact against XGrammar).
- **✅ Done (2026-10-21).** `ir.py` + `json_schema.py` + `parser.py` + `naive.py`.
  The parser state is a set of persistent stacks (handling `anyOf`
  nondeterminism), with tail-call elimination for repetition and XGrammar's
  UTF-8 rules (no overlong forms, ≤ U+10FFFF, surrogates allowed). It does not
  implement XGrammar's lookahead assertion, which doesn't change the language.
  Verified by bit-exact masks on GPT-2 and Llama-3 (demo, synthetic, and
  edge-case tool sets), plus byte-level language fuzzing on edge schemas
  (`tests/test_json_schema.py`). Cost: about 0.3 s per mask on GPT-2, which is
  the baseline Stage 2 has to beat.

### Stage 2 — XGrammar-style adaptive token-mask cache (Oct 19 – Nov 4) · Boyao
- At compile time, classify each token, for each automaton position, as
  context-independent (accepted or rejected) or context-dependent. Store each
  entry in the cheapest form (accepted list, rejected list, or bitset).
- At runtime, merge the cached masks and check only the context-dependent tokens
  against the full stack. Walk a prefix trie over the sorted vocabulary.
- Report compile time, cache memory, and the fraction of context-dependent tokens.
- **Mid-term report (Nov 4):** configurations (2) and (3) compared with XGrammar
  on the mask microbenchmark (GPT-2 50K / Llama-3 128K vocabularies).
- **✅ Done (2026-10-21).** `vocab_trie.py` + `cached.py`, plus **context
  expansion** (FOLLOW sets) and string-escape inlining. These cut Llama-3 p99 by 6–8×.
  Ablations: `cached_noexp`, `cached_lazy`. Mean mask time 58–388 µs vs. 170–840 ms
  (naive) and 13–25 µs (XGrammar, C++). See
  [results](results/2026-10-21_stage2_cached/README.md).

### Stage 3 — XGrammar 2-inspired dispatch and compilation (Nov 5 – Nov 25) · Zhanqiu
- `grammar/dispatch.py`: **TagDispatch** switches from free text to the tool-call
  grammar on a trigger. Once the `name` is decoded, it switches to that tool's
  argument grammar.
- **Lazy (JIT) compilation:** compile a tool's argument grammar and mask cache
  only when that tool is first selected.
- **Cross-schema cache:** hash-cons grammar fragments by canonical form
  (`location`, `date`, enums, ...) and share their mask-cache entries across tools
  and requests. Optional extension: LRU vs. compile-cost-aware eviction.
- Measure time-to-first-constrained-token, compile time, cache hit rate, and
  memory vs. #tools (1/4/16/32) × overlap (low/medium/high) × static vs. dynamic tool sets.
- **✅ Done (2026-10-21).** Content-addressed rules + a `(position, FOLLOW)` store
  shared across schemas and requests (FOLLOW widened to the standard JSON follow
  set), a whole-grammar LRU, per-tool JIT, and TagDispatch (`Dispatch` IR element,
  Aho–Corasick trigger automaton) matching XGrammar's structural tags. Whitespace
  is inlined (`Repeat`) and step() is memoized during classification.
  Warm time to first mask: static 0.1–2.3 ms (= XGrammar's compiler cache),
  dynamic 8–79 ms (5–20× faster than recompiling, ~2× XGrammar at 32 tools,
  with a 0.1–0.2 MB store vs 10–14 MB). See
  [results](results/2026-10-21_stage3_toolgrammar/README.md).

### Integration and profiling (continuous) · Zhanqiu
- MiniTorch integration: already in place (`model/`, `decoding/`).
- **✅ Done (2026-10-21): MiniTorch inference performance.** The memory pool,
  resident weights and copy fixes bring a decode step from 1,509 ms to 171 ms
  ([docs/CHANGES.md §4](docs/CHANGES.md)). Optional next step: keep activations
  on the device across ops. The original analysis:
- *Device-resident MiniTorch tensors.*
  `scripts/profile_step.py` shows each CUDA op copying host↔device, including
  re-uploading the weights (`lm_head` alone takes 339 ms per step). Keep the weights
  and the KV cache on the GPU (e.g. persistent device buffers in
  `cuda_kernel_ops`) so that only the logits return to the host. Target: a decode
  step of tens of ms, where a µs-to-ms grammar overhead becomes measurable.
- Replace the numpy `apply_bitmask_inplace` (unpacking 50K bits, ~0.2 ms) with a
  vectorized or GPU kernel.
- Overlap the CPU mask computation with the GPU forward pass (XGrammar's
  CPU/GPU overlap): compute the mask for step t+1 while the forward pass for
  step t is running.
- Profile per-phase latency in `generate()`. Reduce MiniTorch forward overhead
  where it hides the grammar overhead (e.g. host↔device copies).

### Evaluation matrix (Nov 16 – Dec 3)

| Config | Engine flag | What it isolates |
|---|---|---|
| (1) unconstrained | `none` | model-only throughput |
| (2) naive | `naive` | cost of vocabulary-wide checking |
| (3) XGrammar-style cache | `cached` | adaptive mask cache |
| (4) full ToolGrammar | `toolgrammar` | + dispatch, lazy and cross-schema compilation |
| reference | `xgrammar` | official implementation (differential + baseline) |
| other engines | `llguidance`, `outlines`, `lmfe` | on-the-fly Earley + lexer / regex-DFA token index / character-level walk (mask microbenchmark only) |

Metrics: grammar compile latency, per-step mask latency (`bench_mask.py`),
end-to-end tokens/s and overhead relative to (1) (`bench_e2e.py`), cache hit
rate and memory (`engine.stats()`), and schema-valid rate (`eval/validate.py`).
Ablations turn off the mask cache, dispatch, lazy compilation, and cross-schema
reuse one at a time. Tool-selection accuracy is **not** a goal: GPT-2 is not
tuned for tool calling, so the valid rate only checks that the constraint
mechanism works.

### Milestones
- **Minimum deliverable:** a correct MiniTorch constrained decoder with an adaptive
  token-mask cache that measurably beats naive checking (Stages 1–2).
- **Second milestone:** dynamic dispatch and cross-schema caching (Stage 3).
- Presentation Dec 4 · final report Dec 6.
