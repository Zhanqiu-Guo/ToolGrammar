# Change log

Every change in this repository relative to the MiniTorch **hw4** code base
(`llmsys_hw4`), grouped by stage. Each entry gives the file, what changed, and
why. Newest work goes at the bottom of each section; keep this file current
with every commit.

Legend: **[mod]** modified hw4 file · **[new]** new file · **[del]** removed hw4 file · **[fix]** bug fix

---

## 0. Scaffold from hw4 (commit `314f4cb`, 2026-10-21)

### Taken from hw4 unchanged
`minitorch/{autodiff,cuda_ops,module,modules_basic,nn,operators,optim,scalar,scalar_functions,tensor,tensor_data,tensor_functions,testing}.py`,
`src/{combine,softmax_kernel,layernorm_kernel}.cu`, `src/includes/*`,
`tests/minitorch/{strategies,tensor_strategies,test_operators,test_tensor_data,test_tensor_general}.py`.
These include our hw1–hw4 solutions. **Exceptions:** `tensor.py`, `tensor_data.py`,
`tensor_functions.py`, `tensor_ops.py`, `fast_ops.py`, `cuda_kernel_ops.py` and the
`src/*.cu` kernels are modified (below and in section 4).

### Removed (training-only, not needed for inference / grammar work)
| | What | Why |
|---|---|---|
| [del] | `minitorch/datasets.py`, `minitorch/fast_conv.py`, `minitorch/scalar_modules.py`, `minitorch/modules.py`, `minitorch/tmp.py` | unused by inference |
| [del] | `minitorch/modules_transfomer.py` (`DecoderLM`) | replaced by `toolgrammar/model/gpt2.py` (fixed 4 layers, FFN 256, no pretrained weights) |
| [del] | `project/run_machine_translation.py`, `record_training_time.py`, `run_hw4_training.sh`, `kernel_tests/`, `test_utils.py`, `training-times.log`, `workdir_*` | machine-translation training and its logs |
| [del] | `tests/test_{autodiff,conv,module,modules,modules_transformer,neural_network,nn,scalar,scalar_autograd,tensor}.py`, `tests/profile_transformers.py` | cover removed or training-only code (the kept tests cover tensor ops, operators and basic modules) |

### Modified hw4 files
| | File | Change | Why |
|---|---|---|---|
| [mod] | `minitorch/__init__.py` | drop `datasets`, `fast_conv`, `modules_transfomer` imports; export `modules_basic` | removed modules |
| [mod] | `minitorch/cuda_kernel_ops.py` | load `cuda_kernels/*.so` relative to the package, not the CWD | scripts and tests run from any directory |
| [mod] | `minitorch/tensor_ops.py` | fused-op attributes (`attn_softmax_*`, `layernorm_*`) read with `getattr(..., None)` | `FastOps` (CPU) has no fused ops, so `TensorBackend(FastOps)` crashed |
| [fix] | `minitorch/fast_ops.py` | `matrix_multiply` flattens >3-D batched inputs to 3-D | the numba kernel only supported 3-D; 4-D attention matmuls on CPU gave **wrong results** (GPT-2 logits off by up to 71) |
| [fix] | `tests/minitorch/test_modules_basic.py` | layernorm test input created with `requires_grad=True` | test read `x.grad` without requesting gradients (6 failures in the original hw4 test) |
| [mod] | `compile_cuda.sh` | also builds `softmax_kernel.so` and `layernorm_kernel.so` | hw4 script only built `combine.so` |
| [mod] | `setup.py`/`setup.cfg` → `pyproject.toml` | package `toolgrammar` + `minitorch` | installable project |

### New
| | File | What |
|---|---|---|
| [new] | `toolgrammar/model/gpt2.py` | inference-only GPT-2 on MiniTorch: any GPT-2 config, weights as plain tensors (no autograd graph), host-side KV cache, `lm_head` on the last position only, embedding gather, optional hw4 fused kernels |
| [new] | `toolgrammar/model/weights.py` | HF `model.safetensors` → numpy → MiniTorch (Conv1D is already (in, out)); `make_backend("cpu"/"cuda")` |
| [new] | `toolgrammar/model/hf_reference.py` | PyTorch/HF GPT-2 with the same interface (parity tests, XGrammar baseline) |
| [new] | `toolgrammar/decoding/{generate,sampling}.py` | decode loop with a grammar hook, timing each phase separately; greedy / temperature / top-k |
| [new] | `toolgrammar/grammar/{base,bitmask,tokenizer_info,xgrammar_backend}.py` | engine/matcher interface, XGrammar-compatible packed bitmask, vocab → bytes, official XGrammar adapter |
| [new] | `toolgrammar/workloads/*`, `data/tools/demo_tools.json` | tool-call schema, BFCL loader + normalizer, synthetic tool sets (#tools / complexity / overlap), prompts, random valid instances |
| [new] | `toolgrammar/eval/{validate,replay}.py` | `jsonschema` validation; model-free trace replay with bit-exact diffing against a reference |
| [new] | `scripts/{generate,bench_mask,bench_e2e}.py`, `scripts/slurm/*` | CLI, benchmarks, PSC job scripts |
| [new] | `tests/test_{gpt2,generate,bitmask,tokenizer_info,workloads,engine_conformance}.py` | parity vs HF (CPU / CUDA / fused), conformance vs XGrammar |

### Bugs fixed during the scaffold
| | Where | Bug | Fix |
|---|---|---|---|
| [fix] | `grammar/tokenizer_info.py` | O(V²) scan for padding ids (`set(vocab.values())` rebuilt per id): 457 s for Llama-3 | compute the set once: 2.8 s |
| [fix] | `eval/replay.py` `make_traces` | Llama-3 `encode` prepended BOS → valid traces rejected | `add_special_tokens=False` |
| [fix] | `tests/conftest.py` | torch + numba each spawned one thread per core → 10× slower CPU tests | cap OMP/NUMBA/MKL threads |

## 1. Baseline results (commit `eb370cd`)

| | File | What |
|---|---|---|
| [new] | `scripts/profile_step.py` | cProfile of one MiniTorch decode step plus per-layer timings |
| [new] | `results/2026-10-21_xgrammar_baseline/` | XGrammar mask microbenchmark, end-to-end MiniTorch run, decode-step profile |
| [new] | `docs/xgrammar_reference.md` (commit `aa059a4`) | XGrammar's generated EBNF: the target language for Stage 1 |

## 2. Stage 1 — compiler + naive matcher (commit `d4f2a49`)

| | File | What |
|---|---|---|
| [new] | `toolgrammar/grammar/ir.py` | grammar IR: `Lit` / `CharClass` / `Ref`, rules = alternatives of sequences, right-recursive repetition helpers |
| [new] | `toolgrammar/grammar/json_schema.py` | schema subset → IR with the same language as XGrammar (`any_whitespace=False`, strict): separators `", "` / `": "`, properties in declaration order with optional ones skippable, XGrammar's integer/number/string/escape rules, enum/const as JSON literals, `anyOf`/`oneOf`, type lists, untyped → any JSON; unsupported keywords raise |
| [new] | `toolgrammar/grammar/parser.py` | byte-level nondeterministic PDA: state = set of persistent stacks, tail-call elimination, UTF-8 validation matching XGrammar (lead C2–F4, no overlong forms, ≤ U+10FFFF, surrogates allowed) |
| [new] | `toolgrammar/grammar/naive.py` | per-token mask over the whole vocabulary; stop tokens only when the grammar can end; special tokens never; rollback |
| [mod] | `toolgrammar/workloads/tool_call.py` | normalizer also strips value constraints (`minimum`, `maximum`, `pattern`, …) | outside the supported subset; both engines then see the same schema |
| [fix] | `toolgrammar/eval/replay.py` | compare only the first V bits of the bitmask | padding bits of the last 32-bit word are unspecified (XGrammar sets them differently) |
| [new] | `tests/test_json_schema.py` | byte-level language fuzzing vs XGrammar (numbers, escapes, invalid UTF-8, property order, anyOf, enums, any-typed) |
| [mod] | `tests/test_engine_conformance.py` | adds an edge-case tool set, the Llama-3 tokenizer, a per-engine trace count, and a `slow` mark for naive |
| [new] | `results/2026-10-21_stage1_naive/` | naive vs XGrammar mask latency |

## 3. Stage 2 — adaptive token-mask cache

| | File | What |
|---|---|---|
| [mod] | `toolgrammar/grammar/parser.py` | `CONTEXT` parent marker and `CTX` configuration: a frame with an unknown caller emits `CTX` when its rule completes, instead of popping | lets a position be matched with the stack unknown, which is how the cache classifies tokens |
| [new] | `toolgrammar/grammar/vocab_trie.py` | byte trie of the matchable vocabulary; tokens numbered in DFS order, so each subtree is a contiguous id range; built once per tokenizer |
| [new] | `toolgrammar/grammar/cached.py` | `MaskCache`: for each grammar position, a trie DFS classifies tokens as accepted / rejected / context-dependent; a dead prefix classifies its whole subtree; adaptive storage (the shorter of the accepted/rejected lists, plus context-dependent ids). `CachedMatcher`: union of cached sets over configurations, re-checks only context-dependent tokens against the real stack. `CachedEngine` precomputes every position at compile time; `LazyCachedEngine` (`cached_lazy`) classifies on first use (ablation) |
| [new] | `toolgrammar/grammar/ir.py` `first_follow()` | byte-level FIRST / FOLLOW / nullable sets for every rule |
| [mod] | `toolgrammar/grammar/cached.py` | **context expansion**: a path that leaves the rule may continue only with a byte in FOLLOW(rule), so most boundary-crossing tokens are rejected at compile time (on by default; `cached_noexp` turns it off) | Llama-3 p99 6–8× lower; context-dependent tokens per position at most 94 instead of 2,030 |
| [mod] | `toolgrammar/grammar/json_schema.py` | string escapes inlined into `basic_string_sub` (no separate `basic_escape` rule) | same language; before, the escape rule's FOLLOW was "any string char", leaving 6,072 (GPT-2) / 11,242 (Llama-3) tokens context-dependent at escape positions |
| [mod] | `toolgrammar/grammar/__init__.py` | registers `cached_lazy` and `cached_noexp` (ablations) |
| [new] | `tests/test_cached.py` | trie ranges, cache entries partition the vocabulary, lazy == eager masks |
| [new] | `results/2026-10-21_stage2_cached/` | cached / cached_noexp / cached_lazy / XGrammar mask latency, compile time, cache memory |

## 4. MiniTorch inference performance (decode step 1,509 ms → 171 ms on a V100)

Profiling (`scripts/profile_step.py`) showed the time was not compute: every op
re-allocated device memory, re-uploaded weights, and copied whole storages on
the host. All GPU correctness tests (GPT-2 parity on CPU / CUDA / fused, hw4
MiniTorch tests) pass after these changes.

| | File | Change | Why / effect |
|---|---|---|---|
| [new] | `src/includes/device_pool.h` | header-only caching allocator (`poolMalloc` / `poolFree`, size-keyed free list, reuse when request ≤ block ≤ 2× request, flush on OOM) and persistent buffers (`registerPersistentImpl`, `uploadInput`) | hw4 did `cudaMalloc` + `cudaFree` for every argument of every op (thousands per decode step; `cudaFree` also synchronizes) |
| [mod] | `src/combine.cu` | `cudaMalloc`/`cudaFree` → pool; storage inputs (`a`, `b`, `in`) go through `uploadInput`, which reuses a resident copy if the host array is registered; exports `RegisterPersistent` / `UnregisterPersistent` | weights uploaded once instead of every call |
| [mod] | `src/softmax_kernel.cu`, `src/layernorm_kernel.cu` | `cudaMalloc`/`cudaFree` → pool | same as above |
| [mod] | `minitorch/cuda_kernel_ops.py` | `register_persistent(tensor)` (ctypes binding; a `weakref.finalize` unregisters when the host array is freed, so a reused address never hits a stale device copy); softmax backward copies `out_grad` explicitly before the in-place kernel | resident weights; keep hw4 semantics after the `astype` change |
| [mod] | `minitorch/tensor_data.py` | `storage.astype(float32, copy=False)` | hw4 copied the entire storage whenever a tensor was made from it (every `view`); `lm_head`'s 154 MB weight was copied on every call |
| [mod] | `minitorch/tensor_functions.py` | `Attn_Softmax.forward` copies its input explicitly before the in-place kernel | it relied on the old implicit copy |
| [mod] | `minitorch/tensor.py` | `contiguous()` returns `self` when already contiguous (as in PyTorch) | hw4 always ran a GPU copy kernel; `matrix_multiply` calls `b.contiguous()` on every 2-D weight, i.e. a 154 MB round trip per `lm_head` call |
| [mod] | `toolgrammar/model/gpt2.py`, `toolgrammar/model/weights.py` | `GPT2.make_resident()`; `load_gpt2(..., resident_weights=True)` registers all weights on CUDA | |
| [new] | `scripts/slurm/perf_check.sh` | rebuild kernels + profile + GPU correctness tests | |

Per-op timings for 1 token, before → after: `lm_head` 339 → 4.9 ms, `fc_in` 22.8 → 0.9 ms,
`q_proj` 8.4 → 0.7 ms; decode step 1,509 → 171 ms (fused kernels), 261 ms (unfused).
Remaining cost is mostly fixed per-op overhead (~300 small ops per step: shape/stride
uploads, result download, synchronization). Next step if needed: keep activations on
the device across ops.

## 5. End-to-end results after the fix

| | File | What |
|---|---|---|
| [mod] | `scripts/slurm/bench.sh` | runs the end-to-end benchmark for all engines (demo + BFCL) and a profile into `$OUT` |
| [mod] | `scripts/bench_e2e.py` | records `finish_reasons` (`stop` / `length` / `grammar_error`) | two BFCL outputs were invalid only because they hit `--max-new-tokens` |
| [new] | `results/2026-10-21_e2e_after_minitorch_fix/` | unconstrained / naive / cached / XGrammar end to end on GPT-2 |

## 6. Stage 3 — ToolGrammar engine (sharing, per-tool JIT, TagDispatch)

All three mechanisms keep masks bit-identical to XGrammar: JSON mode is checked
against `compile_json_schema`, tag mode against `compile_structural_tag`
(`tests/test_dispatch.py`, `tests/test_engine_conformance.py`).

| | File | Change | Why |
|---|---|---|---|
| [mod] | `toolgrammar/grammar/json_schema.py` | **content-addressed rules**: every rule is named after a hash of its canonical sub-schema (`canonical()`: semantic keys only, property order kept, `required` as a set), and compiles into an optional shared `Grammar` | identical fragments across tools, schemas and requests become the same rules, so their cache entries can be shared |
| [mod] | `toolgrammar/grammar/json_schema.py` | `any_whitespace=True` mode: `[ \n\r\t]*` around structural characters, same placement as XGrammar | XGrammar uses it inside structural tags; language-fuzzed against XGrammar in both modes |
| [mod] | `toolgrammar/grammar/ir.py` | `Repeat(CharClass)`: inline zero-or-more (used for whitespace) | a separate `ws` rule left 2,652 tokens context-dependent per whitespace position (FOLLOW = anything); inlining fixed tag-mode p99 22.9 ms → 0.35 ms |
| [mod] | `toolgrammar/grammar/ir.py` | `Dispatch(triggers, targets)` + `TriggerAutomaton` (Aho–Corasick DFA): XGrammar `TagDispatch` semantics (free text of any bytes; a completed trigger must dispatch; free text may end anywhere) | structural-tag tool calling |
| [mod] | `toolgrammar/grammar/ir.py` | `reachable()`; `first_follow(g, root)` limited to rules reachable from `root`; FIRST/FOLLOW handle `Repeat` and `Dispatch` | per-grammar FOLLOW sets in a shared rule table |
| [mod] | `toolgrammar/grammar/parser.py` | `Parser(grammar, root)`; `_enter()` shared by `Ref` and `Dispatch`; stepping for `Repeat` / `Dispatch` | shared rule table with many roots; new elements |
| [mod] | `toolgrammar/grammar/cached.py` | split into `MaskStore` (entries keyed by (position, FOLLOW), shareable) and `MaskCache` (per-grammar view: root, FOLLOW, hits); `step()` memoized inside the classification DFS; `Dispatch` positions = trigger-automaton states | sharing across grammars; compile time 590 → 248 ms (JSON), 2.9 → 1.4 s (tags) |
| [new] | `toolgrammar/grammar/dispatch.py` | `ToolGrammarEngine`: one content-addressed grammar plus one `MaskStore` per engine (cross-schema / cross-request reuse); FOLLOW widened to the standard JSON follow set when contained in it, so string/number entries are shared by every grammar; policies `jit` (envelope at compile time, a tool's argument positions on first entry into that tool, found by walking the stack), `eager`, `lazy`; `compile_tool_tags`. `toolgrammar_eager` ablation | Stage 3 |
| [mod] | `toolgrammar/grammar/dispatch.py` | whole-grammar LRU cache (128 entries, keyed by the canonical tool list; evicting it keeps the fragment store) | static tool sets: warm compile 2–27 ms → 0.1–2.3 ms, like XGrammar's compiler cache |
| [new] | `toolgrammar/grammar/structural_tag.py` | tag grammar `text ::= TagDispatch("<function=" → group)`, `wrap_k ::= tag_k text`, content-addressed `tag_k ::= "name>" args "</function>"` | same format as XGrammar structural tags |
| [mod] | `toolgrammar/grammar/{base,naive,cached,xgrammar_backend}.py` | `compile_tool_tags()` on every engine (XGrammar via `compile_structural_tag`); `any_whitespace` engine option | differential testing of tag mode |
| [mod] | `toolgrammar/workloads/instances.py` | `random_tagged_text()`: free text with tricky partial triggers + tagged calls | tag-mode traces |
| [mod] | `scripts/generate.py`, `scripts/bench_mask.py` | `--format json|tags` | tag-mode generation and mask benchmark |
| [new] | `scripts/bench_compile.py` | request-stream benchmark: #tools × overlap × static/dynamic; cold/warm compile, time to first mask, total grammar time | Stage 3 evaluation |
| [new] | `tests/test_dispatch.py` | shared-engine sequences vs XGrammar (both whitespace modes), reuse across requests, JIT warms only the selected tool, widened FOLLOW ⊇ exact, jit = eager = lazy masks, tag mode vs XGrammar (GPT-2 / Llama-3), free-text semantics | |
| [mod] | `tests/test_json_schema.py` | fuzzing in both whitespace modes; root is now content-addressed | |
| [new] | `results/2026-10-21_stage3_toolgrammar/` | request-stream compile benchmark (GPT-2 full grid, Llama-3 subset), tag- and JSON-mode mask latency | |

## 7. C++ core (port of the hot paths)

Same algorithms as the Python engines, which stay the reference. Masks are
bit-identical to the Python engines and to XGrammar (`tests/test_cpp.py`, plus the
`*_cpp` cases in `test_engine_conformance.py` / `test_dispatch.py`). Grammar
compilation (JSON Schema → IR), FIRST/FOLLOW, content addressing, FOLLOW widening
and tool maps stay in Python.

| | File | Change | Why |
|---|---|---|---|
| [new] | `toolgrammar/csrc/core.cpp` | pybind11 module `toolgrammar._core`: `Vocab` (token bytes + DFS-numbered byte trie), `Store` (grammar synced from the IR; interned frames and states, so a parser state is an int id; `step()` / `expand()` / UTF-8 / `Repeat` / `Dispatch` as in `parser.py`; trie classification with a per-classification step memo; entries keyed by (position, FOLLOW id)), `View` (per-grammar root, FOLLOW ids, per-tool JIT), `Matcher` (fills the packed int32 bitmask in place: word-level OR of cached sets, re-check of context-dependent tokens, rollback) | Python mask merging and per-byte parsing dominated latency |
| [new] | `toolgrammar/grammar/cpp.py` | `GrammarSync` (pushes new or redefined IR rules to the C++ store), element encoding, `CppMatcher`, engines `cached_cpp` (Stage 2 semantics), `toolgrammar_cpp` / `toolgrammar_cpp_eager` (Stage 3 semantics) | |
| [mod] | `toolgrammar/grammar/dispatch.py` | compile logic split: `_finish()` hook (build cache view + precompute) and `_envelope_rules()` | shared by the Python and C++ Stage 3 engines |
| [mod] | `toolgrammar/grammar/__init__.py` | registers `cached_cpp`, `toolgrammar_cpp`, `toolgrammar_cpp_eager` | |
| [mod] | `toolgrammar/grammar/xgrammar_backend.py` | the torch view of the bitmask is cached per array | benchmarks no longer charge `torch.from_numpy` to XGrammar |
| [new] | `compile_core.sh` | builds `toolgrammar/_core*.so` with g++ + pybind11 (CPU, any node) | |
| [mod] | `scripts/slurm/{test_gpu,bench,perf_check}.sh` | also build the C++ core; `bench.sh` takes `ENGINES` / `BFCL_ENGINES` | |
| [new] | `tests/test_cpp.py` | C++ == Python on JSON and tag traces (Stage 2 + Stage 3 sequences), whitespace mode vs XGrammar, matcher state (invalid token, termination, rollback, reset), store sharing | |
| [mod] | `tests/test_engine_conformance.py`, `tests/test_dispatch.py` | include C++ engines; skip if the core is not built | |
| [mod] | `requirements.txt` | `pybind11` | |
| [mod] | `toolgrammar/csrc/core.cpp` | fix: per-tool JIT warms a tool only on a cache miss | it warmed every tool on the first mask, because all tools' envelope configurations are alive at `{"name": "`; regression test `test_cpp_jit_warms_only_selected_tool` |
| [new] | `results/2026-10-21_cpp_port/` | C++ vs Python vs XGrammar: mask latency (JSON + tags), request stream, end to end (all configurations) | |

## 8. Mid-term report

| | File | What |
|---|---|---|
| [new] | `reports/midterm/main.tex`, `main.pdf` | mid-term report in the proposal's MLSys 2024 template (`mlsys2024.sty`, `[accepted]`, course notice) |
| [new] | `reports/midterm/reference.bib` | the proposal's bibliography plus Outlines |
| [new] | `reports/midterm/build.sh`, `reports/midterm/forloop.sty` | pdflatex + bibtex build; `forloop.sty` (LGPL, generated from CTAN `forloop.dtx`) bundled because PSC's TeX Live 2018 lacks it |

## 9. Full evaluation (grid, hit rates, dispatch ablation, repeats)

| | File | Change | Why |
|---|---|---|---|
| [mod] | `toolgrammar/grammar/cached.py`, `toolgrammar/csrc/core.cpp` | store counters `store_lookups` / `store_built` (a lookup = first resolution of a position by a grammar) | report cache hit rate (proposal metric) |
| [mod] | `toolgrammar/csrc/core.cpp` | per-view local cache in `View` (as Python's `MaskCache.local`); per-tool JIT condition now identical to Python (warm a tool on its first lookup miss in this grammar) | Python and C++ hit rates now agree exactly |
| [mod] | `toolgrammar/grammar/naive.py`, `cpp.py`; `eval/replay.py` | `n_configs` on matchers; replay records parser configurations per step | measure what dispatch saves |
| [new] | `toolgrammar/workloads/tool_call.py` `undispatched_tool_call_schema()` | ablation grammar `{"name": enum(all), "arguments": anyOf(all args)}`: name and arguments not tied | dispatch ablation (proposal); test in `tests/test_workloads.py` |
| [mod] | `scripts/bench_mask.py` | `--format undispatched`, `--seed`, `--repeats` | |
| [mod] | `scripts/bench_compile.py` | `--complexity` (list), `--repeats`; records `warm_store_hit_rate`, `warm_grammar_cache_hit_rate` | full grid, hit rates, variance |
| [mod] | `scripts/bench_e2e.py` | `--grammar undispatched`, `--rep` | end-to-end dispatch ablation and repeats |
| [new] | `scripts/summarize.py` | aggregate repeated rows to mean ± std | |
| [new] | `scripts/slurm/e2e_repeats.sh`, `results/2026-10-22_full_eval/run_cpu.sh` | the full evaluation (GPU and CPU parts) | |
| [new] | `results/2026-10-22_full_eval/` | full evaluation results | |
| [mod] | `reports/midterm/main.tex` | updated with the full evaluation: infrastructure note (PSC instead of the proposal's RTX 5080), means over 3 repeats, full grid, hit rates, dispatch ablation (micro + end to end), revised remaining work | |

## 10. Review fixes (2026-10-29)

Found in a code review. None of them changes the grammar of any benchmark workload
(demo, synthetic and BFCL schemas are normalized: string enums, closed objects with
`properties`), so the reported results are unaffected.

| | File | Bug | Fix |
|---|---|---|---|
| [fix] | `toolgrammar/grammar/vocab_trie.py` `get_trie`, `toolgrammar/grammar/cpp.py` `get_vocab` | caches keyed by `id(tokenizer_info)` outlived the object, so a new `TokenizerInfo` at a reused address could get another tokenizer's trie (seen 1 in 12 times for GPT-2 → Llama-3; the C++ matcher then left every token ≥ 50,272 allowed) | `weakref.finalize` drops the entry when the `TokenizerInfo` is freed (as `register_persistent` does for device copies); tests `test_trie_cache_released_with_tokenizer_info`, `test_cpp_vocab_released_with_tokenizer_info` |
| [fix] | `toolgrammar/grammar/json_schema.py` `json_literal` | enum/const values serialized with `json.dumps`, but XGrammar writes floats as `%.17g` (`0.1` → `0.10000000000000001`, `1.0` → `1`), integers outside int64 as doubles, containers without spaces, and DEL as `\u007f` | serialize like XGrammar; `test_enum_literals_match_xgrammar` (byte-level, both whitespace modes) |
| [fix] | `toolgrammar/grammar/json_schema.py` | `additionalProperties: true` / a schema was silently treated as `false`; an object with `required` or `additionalProperties: false` but no `properties` accepted any object (XGrammar: only `{}`); `enum: []`, `anyOf: []`, `type: []` compiled to a rule matching nothing | raise `NotImplementedError` / `ValueError`; such objects compile to `{}`; `additionalProperties` is part of `canonical()` so `{"type": "object"}` and its closed form get different content addresses; `random_instance` follows the same rule; tests `test_objects_without_properties_match_xgrammar`, `test_unsupported_keywords_rejected`, `test_canonical_distinguishes_closed_objects` |
| [fix] | `minitorch/fast_ops.py` `matrix_multiply` | the >3-D path (section 0) only handled identical batch dims; e.g. `(2,3,4,5) @ (1,3,5,6)` or a 2-D/3-D operand against a 4-D one fell through to the 3-D kernel and gave wrong results (GPT-2 is unaffected: its 4-D matmuls have equal batch dims) | broadcast the batch dims first; `tests/minitorch/test_fast_matmul.py` (CPU, vs NumPy) |
| [fix] | `minitorch/nn.py` | on a GPU machine without `./compile_cuda.sh`, `import minitorch` failed (`max_reduce` loads the CUDA kernels at import), so the README's CPU test command errored at collection | fall back to the CPU reduce when the kernels are missing |
| [mod] | `README.md` | Tests: note which tests skip without `xgrammar`, the C++ core or the CUDA kernels | |
| [mod] | `reports/midterm/main.tex`, `main.pdf` | review corrections: the `xgrammar` 0.2.8 baseline already includes XGrammar-2's TagDispatch, Earley parser and cross-grammar cache (it reuses part of the work across tool sets); XGrammar compiles multi-threaded, ours single-threaded; memory columns are not the same quantity; store hits come mostly from shared generic fragments and recurring tools; only mask microbenchmarks diff every mask; the demo e2e set is 4 queries run twice; captions' std bounds, ranges and rounding corrected; Table 1 gains the full ToolGrammar (JIT) row | the previous text overstated several comparisons. Also added: RQ → experiment mapping, bottleneck analysis, how we differ from XGrammar-2, limitations, like-for-like comparisons as remaining work |
| [new] | `docs/HANDOFF.md`; `README.md` links it | what the 2026-10-29 review changed and why, verification, open items for the final | |

## 11. Final evaluation: like-for-like baselines, decode-loop integration, instrumentation (2026-11-24)

Benchmark and instrumentation work for the final report. No engine's masks change: the suite
still requires bit-identical masks from the Python engines, the C++ core and XGrammar.

### Fair comparisons
| | File | Change | Why |
|---|---|---|---|
| [mod] | `toolgrammar/grammar/__init__.py` | engine specs `name@key=value,...` (`parse_engine_spec`), e.g. `xgrammar@max_threads=1`, `toolgrammar_cpp@widen_follow=false` | benchmark variants of an engine without one registry entry each |
| [mod] | `toolgrammar/grammar/xgrammar_backend.py` | `max_threads` option (default: XGrammar's own default of 8) | our engines compile on one thread; XGrammar's default pool also turned out to be slower than one thread on warm caches (thread wake-up per parser state) |
| [mod] | `toolgrammar/csrc/core.cpp`, `toolgrammar/grammar/cpp.py` | `memory_bytes` (estimated heap of the store: entries, interned frames and states, rules; plus grammar views) and `vocab_bytes` | `store_bytes` only counts token-id lists |
| [new] | `scripts/bench_memory.py` | each engine and stream in a fresh process; reads `RssAnon` after engine construction and after the stream | one basis for all engines, XGrammar included |
| [mod] | `toolgrammar/grammar/dispatch.py`, `cpp.py` | `_init_store()`: the C++ engine no longer builds the Python vocabulary trie | 37 MB of unused Python objects per engine |
| [mod] | `toolgrammar/grammar/dispatch.py` | ablation switches `widen_follow=False` (exact FOLLOW keys) and `grammar_cache_size=0` | isolate the two reuse mechanisms |
| [mod] | `scripts/bench_compile.py` | stream modes `disjoint` (no tool is ever seen twice) and `native` (the tool list of one BFCL example per request); `--workload bfcl:<category>`; per-request series; pool of at least twice the request size; `load1` and CPU calibration per row | separate fragment sharing from tool recurrence; real tool sets; 64 and 128 tools |
| [new] | `toolgrammar/eval/sysinfo.py` | machine and software description, load average, CPU calibration | results come from a shared workstation: disturbed runs must be detectable |

### Decode loop
| | File | Change | Why |
|---|---|---|---|
| [mod] | `toolgrammar/csrc/core.cpp`, `toolgrammar/grammar/bitmask.py` | `apply_bitmask` (word-level, in place) and `masked_argmax` (greedy choice over allowed tokens only); NumPy stays the reference (`apply_bitmask_numpy`) | the NumPy apply (unpack 50K bits, boolean index) was most of the per-step grammar cost |
| [mod] | `toolgrammar/csrc/core.cpp` | `Matcher::fill` / `accept` release the GIL | lets a worker thread compute the mask during the forward pass |
| [mod] | `toolgrammar/decoding/generate.py` | `apply=` (`numpy` / `cpp` / `auto` / `argmax`), `overlap=` (mask of step t computed in a worker thread while the forward pass of step t runs; `mask_wait_s` is what the forward pass did not hide), `prefix_ids` (forced start of the output), `stop_fn`, `decode_tokens_per_s` (steps with a forward pass only) | CPU/GPU overlap as in XGrammar; throughput without the prefill token |
| [mod] | `scripts/bench_e2e.py` | 8 distinct demo queries; `--format tags` with `--force-call`; `--apply`, `--overlap`, `--repeats`; per-phase step times, p50/p99/max of the grammar time per step | mid-term limitations (4 queries run twice, prefill token counted, no tag-mode end to end) |
| [mod] | `toolgrammar/workloads/prompts.py`, `toolgrammar/eval/validate.py` | tag-format few-shot prompt; `validate_tagged_text` | tag-mode end to end |
| [mod] | `toolgrammar/grammar/{naive,cached,cpp,dispatch}.py` | `tag_any_whitespace=False`: compact argument JSON inside structural tags | with XGrammar's any-whitespace tags greedy GPT-2 loops on newlines inside the arguments (same masks, same loop, for both engines) |

### Profiling
| | File | Change |
|---|---|---|
| [mod] | `toolgrammar/csrc/core.cpp` | classification counters: positions classified, trie nodes visited, parser steps, memo hits |
| [mod] | `toolgrammar/grammar/cpp.py` | cumulative compile time per phase (`profile_schema_ms`, `profile_sync_ms`, `profile_follow_ms`, `profile_classify_ms`) |

### Compile-time optimizations
Found with `scripts/profile_compile.py`: on a warm request with 32 tools, 11.4 of 13.0 ms of compile
time was Python (schema compiler 8.6 ms, FIRST/FOLLOW 2.8 ms) and only 1.5 ms was classification;
on new tools, classification took about 10 us per position because every position tried all 256
first bytes of the vocabulary trie. Masks are unchanged (same tests, plus a bit-exact check of
request streams: `scripts/bench_compile.py --check-against`).

| | File | Change | Effect (32 tools, GPT-2, provisional) |
|---|---|---|---|
| [mod] | `toolgrammar/grammar/dispatch.py` | **per-tool compile cache** (`ToolEntry`, LRU keyed by the text of the tool definition): object rule, argument rules, envelope rules and canonical text of each tool; the request's root `anyOf` rule is assembled from the entries under the name the schema compiler would give it. `tool_cache_size=0` turns it off | schema phase of a warm request 8.6 -> 0.8 ms |
| [mod] | `toolgrammar/grammar/json_schema.py` | `canonical()` builds the canonical object in one pass (it parsed and re-serialized every sub-schema at every level); same text | schema phase without the tool cache 8.6 -> 3.2 ms |
| [mod] | `toolgrammar/grammar/ir.py` | `first_follow_masks`: FIRST/FOLLOW with 256-bit integers and cached character-class sets (`first_follow` wraps it and returns the same sets); `Grammar.log` records rule definitions; defining a rule again with the same body is a no-op | FOLLOW 2.8 -> 1.0 ms; `const` / `enum` rules are no longer re-sent to C++ on every compile |
| [mod] | `toolgrammar/grammar/cpp.py` | `GrammarSync` follows the grammar's change log from a cursor (it scanned the engine's whole rule table per compile); FOLLOW ids interned through a per-engine dict | sync cost no longer grows with the number of requests served |
| [mod] | `toolgrammar/csrc/core.cpp` | classifier: `first_bytes(state)` (bytes that can leave a parser state, cached per state) filters trie children before stepping; `step()` reuses its output buffer and uses a small linear `SeenSet` instead of a hash set per call | 290 -> 2-3 parser steps per position; classification 10 -> 1-3 us per position (cold eager compile 43.6 -> 12 ms) |
| [new] | `scripts/profile_compile.py` | per-phase compile profile and classifier work counters over a request stream | |
| [mod] | `scripts/bench_compile.py` | `--check-against`: after timing a request, replay it and compare every mask with a reference engine; `engine_compile_ms` (the engine's own timer, which for XGrammar leaves out our schema normalization) | stream results are now verified bit for bit as well |

### Tail latency of the JIT engine
The mid-term JIT engine had a p99 of about 1 ms and occasional masks of several ms. Two causes:
the per-tool classification itself (now about ten times faster, see above) and the first use of
the JSON string rule, whose few positions each walk most of the vocabulary trie.

| | File | Change | Effect (provisional) |
|---|---|---|---|
| [mod] | `toolgrammar/grammar/cpp.py` | `prewarm` (default on): the C++ Stage 3 engine classifies the string rule under the widened FOLLOW set at construction; `prewarm=False` is the ablation; `prewarm_ms` in `stats()` | first mask inside a string value 2.7 ms -> 0.1 ms (GPT-2), 9.9 ms -> 0.1 ms (Llama-3); the cost moves to engine construction |
| [mod] | `toolgrammar/csrc/core.cpp` | third storage form for mask entries: when the rejected list is the short one, the accepted set is also kept as a packed bitmask (`Entry::dense`) and the matcher ORs words; the matcher no longer copies the configuration list or the vocabulary bitmask per mask | no allocation and no per-token clearing on the mask path |
| [mod] | `scripts/bench_memory.py` | `engine_init_ms`: engine construction time in a fresh process | prewarm and the vocabulary trie are paid at construction, so construction time is reported next to cold compile time |

### Lazy per-tool argument grammars (XGrammar-2's JIT grammar compilation)
With the per-tool cache a request made of new tools still compiled every tool's argument grammar,
although a call uses one of them. llguidance, which precomputes nothing, was then faster than us
on tool sets it had never seen (4.9 vs 8.3 ms at 32 tools).

| | File | Change | Effect (32 / 128 new tools per request, GPT-2, provisional) |
|---|---|---|---|
| [mod] | `toolgrammar/grammar/cpp.py` | `lazy_tools` (default with the JIT policy): a request builds, per tool, only `lazybranch ::= "\"<name>\"" lazytail` and `lazytail ::= ", \"arguments\": " lazyargs "}"`, with `lazyargs` declared but not defined; the root is `toolhead lazychoice` (`{"name": ` once, then one branch per tool). `_build_lazy()` compiles a tool's argument grammar when a call first enters it and refreshes the grammar view (new rules, FOLLOW ids). `lazy_tools=False` is the earlier JIT (all grammars compiled up front, classification deferred) | total grammar time per request 8.3 -> 1.4 ms (32 tools), 33.7 -> 4.0 ms (128 tools); cold first mask 8.0 -> 0.8 ms |
| [mod] | `toolgrammar/csrc/core.cpp` | `Store::set_lazy`; entering a lazy rule throws `LazyRule(rule)` before anything is committed (no mask entry stored, matcher state not advanced); `View::refresh`; the JIT trigger now depends on the rule a position belongs to (`jit_rules_`), not on whether the position is in the view's cache | a refresh must not make name positions look like misses and warm every tool |
| [mod] | `toolgrammar/grammar/cpp.py` | `CppMatcher` repeats `fill` / `accept` / `reset` after building the rule named by `LazyRule` | callers do not see laziness; works from the overlap worker thread too |
| [mod] | `toolgrammar/grammar/dispatch.py` | `_compile_entries()` hook between the per-tool entries and `_finish()` | the lazy engine assembles a different envelope |
| [mod] | `toolgrammar/grammar/xgrammar_backend.py` | `jit=True` passes `enable_dynamic_compilation` (XGrammar's own opt-in JIT, from 0.2.9) | second XGrammar baseline, run against a build of upstream main |

Limitation: a tool whose schema uses an unsupported keyword is now reported when it is first
called, not when the request is compiled.

A 1,053-request BFCL stream (about 4 tools per request, tool sets recur) then showed the lazy
engine slower than the earlier JIT in steady state: every tool built through one grammar made
the other cached grammars recompute FOLLOW over their whole rule set, and each grammar view held
a FOLLOW table as long as the engine's rule table.

| | File | Change | Effect (provisional) |
|---|---|---|---|
| [mod] | `toolgrammar/grammar/ir.py` | `first_follow_masks` returns dicts over the rules considered and takes `seed` = FOLLOW(root), so a sub-grammar's FOLLOW sets can be computed alone (FOLLOW is additive in its sources) | cost follows the rules considered, not the rule table |
| [mod] | `toolgrammar/grammar/cpp.py` | `LazyToolEntry.follow`: FOLLOW sets of a tool's argument rules, computed once when the tool is built (an argument value is always followed by the call's closing brace); a request's FOLLOW sets are the envelope's, read off its shape, united with those of its built tools; `_activate()` hands a view only the tools built since it last looked | FOLLOW phase of a 32-tool request 0.23 -> 0.03 ms; lazy build of a tool 0.49 -> 0.25 ms; BFCL stream mean 0.45 -> 0.34 ms per request |
| [mod] | `toolgrammar/csrc/core.cpp` | `View` keeps FOLLOW ids in a hash map (was a vector indexed by rule id); `View::activate(tool, rules, ids)` replaces the full refresh and clears resolved positions only if a FOLLOW id changed | no per-view table of the engine's rule count |
| [mod] | `scripts/bench_compile.py` | an external engine that rejects a valid call ends that request and is counted (`rejected_requests`); our engines and XGrammar still must accept | llguidance rejects a few of the 1,053 BFCL calls (6 in the final run) |

### Evaluation driver, measurement hygiene, report assets
The final numbers come from one script, run from a frozen checkout so that the code under test
cannot change while it is measured. A first complete run showed rare requests of 50 ms or more in
every engine that allocates Python objects. They were full (generation 2) collections of the
Python garbage collector, which scan every tracked object of the process (tokenizer, PyTorch), and
not engine work: 51 ms with a normal heap, 0.9 ms after `gc.freeze()`. The benchmarks now collect
and freeze before each timed cell, for every engine; the collector stays enabled. The first run is
kept as `results/2026-11-24_first_run/` and the report states the number of affected requests.

A review of the report draft then found that the harness charged the baselines for its own
work. `GrammarEngine.compile_tool_calls` rebuilt `tool_call_schema(tools)` on every request (a deep
copy and the conversion of the BFCL dialect, about 0.023 ms per tool, 0.72 ms at 32 tools), inside
the timed region of XGrammar, llguidance and Stage 2, while the Stage 3 engines skip it through
their per-tool cache. On a static set of 32 tools this was 0.72 of XGrammar's 0.92 ms. Tools are
now converted once, before any timed region, and reach every engine in standard form; the
evaluation was repeated in full (third run), and the second run is superseded.

| | File | Change | Why |
|---|---|---|---|
| [new] | `scripts/run_final.sh` | every experiment of the final report as a named stage (mask microbenchmarks, request streams, ablations, threads, memory, profile, end to end, verification pass); a `.done_<stage>` marker per finished stage, so an interrupted run resumes; waits for a quiet machine before timing; `BEFORE=<checkout>` measures the pre-optimization engine with the current scripts | one command reproduces the report |
| [mod] | `scripts/_bootstrap.py` | `TOOLGRAMMAR_ROOT` selects the checkout whose `toolgrammar` package is imported; `settle_gc()` = `gc.collect(); gc.freeze()` | measure an old commit with today's benchmark; keep full collections of unrelated objects out of the timings |
| [mod] | `scripts/bench_mask.py`, `bench_compile.py`, `bench_e2e.py`, `profile_compile.py` | `settle_gc()` before each timed cell | full collections of unrelated objects stay out of the timings |
| [mod] | `toolgrammar/workloads/tool_call.py` | `NormalizedTool` (a dict subclass), `normalize_tools()`; `normalize_tool()` returns an already normalized tool as is | a caller that normalizes once pays nothing afterwards, in every engine |
| [mod] | `scripts/bench_compile.py`, `bench_mask.py` | tool lists are normalized when the stream or the trace set is built, outside the timed region (unchanged behaviour for older checkouts measured through `TOOLGRAMMAR_ROOT`) | no engine is charged for workload preparation |
| [mod] | `scripts/run_final.sh` | stage `timed_calls`; the CPU stages run before the long end-to-end stages | |
| [new] | `scripts/check_timed_calls.py` | times every grammar call of the request streams (compile, matcher construction, masks, accepts) and reports in which call the lazy engine builds its argument grammars | the stream benchmark times compile + masks only; this shows that no deferred work hides in the calls it does not time |
| [new] | `scripts/make_tables.py` | reads a results directory and writes `reports/final/gen/tab_*.tex` and `gen/numbers.tex` (one TeX macro per number used in the text, including code size and the garbage-collection counts of the first run) | no number in the report is typed by hand |
| [mod] | `scripts/make_tables.py` | `\verifiedMaskSteps` counts the steps of our engines only. The mask stages also list XGrammar as an engine and pass its rows through the same check, and these 115,223 steps had been counted too (473,741 before, 358,518 now) | the report says that our engines were checked on this many steps |
| [new] | `scripts/make_figures.py` | `stream_scaling` (three stream modes and the BFCL stream), `mask_latency` (two vocabularies, a one-panel copy for a report column), `compile_breakdown`, `xgr_threads`, `e2e_step`, `bfcl_stream`; `poster_figures()` writes `poster_stream`, `poster_ablation`, `poster_mask_latency` and `poster_xgr_threads` from the same rows, sized for the poster and set in its font | figures of the report and the poster |
| [new] | `reports/final/main.tex`, `poster.tex`, `gen/`, `figs/` | final report (MLSys template) and poster (36 in by 42 in portrait, the size the course asks for and the default of SCS poster printing; tikzposter) | deliverables |
| [mod] | `reports/final/main.tex`, `poster.tex` | prose revision for readers (2026-11-29): sentences are connected with explicit transitions, each subsection opens by saying what it measures, terms are defined at first use (argument grammar, dispatch, cold and warm requests, the BFCL stream) and every engine variant keeps one name. Details that a table already shows were cut to pay for the added words. Poster block titles name the topic. No number changed | the report and the poster are read by people who did not follow the project |
| [mod] | `reports/final/main.tex`, `poster.tex` | the fix for the XGrammar thread pool is submitted upstream as mlc-ai/xgrammar pull request 1111; the report cites it in a footnote and the poster names it | the text said that a patch was prepared |
| [mod] | `scripts/make_figures.py`, `reports/final/figs/`, `poster.tex` | review before printing (2026-12-02): all figures use the Okabe-Ito colours, and every pair of series that shares a chart is checked under simulated protanopia, deuteranopia and tritanopia (the earlier palette was only checked for neighbouring series; its aqua and magenta lines were close under deuteranopia). A colour now names the software, so the ToolGrammar variants without laziness are a lighter blue. Poster legend: "no reuse across requests" and "all masks precomputed" replace "mask cache only" and "nothing lazy". Poster text: the masking example uses tokens that exist in the GPT-2 vocabulary (`weather`, `time`, `wind`; `eather` is two tokens), the problem block says that compilation is what engines such as XGrammar do to make a mask cheap, and the caption of the main figure says that XGrammar 0.2.8 includes the cross-grammar cache of XGrammar-2 | a reader could not tell which lines were variants of our engine, where the compilation came from, or whether XGrammar-2 was compared |
| [mod] | `reports/final/poster.tex`, `main.tex` | three clarifications from the same review, in the poster and the report: engines such as XGrammar compile the grammar in advance to make a mask cheap, which is where the per-request compilation comes from (introduction); a token is a string of several bytes, so it can end inside a rule or run past its end (token mask cache); the engine does not predict the tool, because the model writes the name before the arguments (lazy tool grammars; poster box 2) | a first-time reader stopped at each of these points |
| [new] | `results/2026-11-24_final/`, `results/2026-11-24_first_run/` | raw rows of the final run and of the first run | every table and figure can be regenerated |

### Tests
| | File | What |
|---|---|---|
| [new] | `tests/test_final_eval.py` | engine specs; XGrammar thread option keeps masks; switches keep masks bit-identical to XGrammar; C++ apply and masked argmax equal NumPy (sizes around word boundaries, padding bits set, ties); overlap and every apply mode give the same tokens; tagged-output validation; stream modes; memory accounting; compact tag grammar (Python = C++); integer FOLLOW sets equal a set-based reference; grammar change log; per-tool cache builds the grammar the schema compiler would build and keys on the definition text; prewarm removes string classification from the first request and keeps masks identical; lazy tools build only the tools that are called, in both whitespace modes, across grammars that share a tool, with accept-only callers, rollback and reset; the C++ parser raises `LazyRule` instead of treating a lazy rule as empty; the lazy engine's per-tool FOLLOW sets equal a fixpoint over the whole grammar after every build |

## 12. Other constrained-decoding engines as baselines (2026-11-24)

Until now the only external baseline was XGrammar. Three more engines now sit behind the
`GrammarEngine` / `GrammarMatcher` interface for the mask microbenchmark. They generate their own
JSON language, so their masks are **not** compared bit for bit with XGrammar's; the requirement is
that every token of a replayed valid call is allowed and accepted. No existing engine changes, and
`bench_mask.py` prints the same rows as before for the existing engines (checked key by key
against the previous script, JSON and tag formats, with `--check-against`).

| | File | Change | Why |
|---|---|---|---|
| [new] | `toolgrammar/grammar/external_backends.py` | `LLGuidanceEngine`, `OutlinesEngine`, `LMFEEngine` and their matchers; packages imported lazily inside the classes | baselines other than XGrammar for the final report |
| [mod] | `toolgrammar/grammar/__init__.py` | registry names `llguidance`, `outlines`, `lmfe`; `EXTERNAL_ENGINES` | engines that must not be diffed against XGrammar |
| [mod] | `scripts/bench_mask.py` | one cell = `run_cell()`; for external engines a rejected valid trace is counted (`rejected_traces`) instead of failing, and `--check-against` is refused | their JSON language differs from ours |
| [mod] | `scripts/bench_mask.py` | `--compile-timeout S` (and `--memory-limit-gb`, default 8): every cell runs in its own process (`--child`, as `bench_memory.py` does); a cell whose engine construction + compile exceeds S seconds, whose process grows past the limit, or that raises, becomes a row with `status` = `timeout` / `oom` / `error`; successful rows get `status: ok` and `peak_rss_mb`. Without the option nothing changes | one slow or failing engine must not kill a run or disappear from the table |
| [mod] | `tests/test_engine_conformance.py` | the bit-exact test skips `EXTERNAL_ENGINES` | not bit-comparable |
| [new] | `tests/test_external_backends.py` | GPT-2, demo + nested synthetic tools: valid traces accepted step by step, no special token ever allowed, stop token allowed exactly at the end, invalid tokens refused without disturbing the matcher, llguidance vocabulary equals ours, forcing only narrows the mask, outlines refuses untyped values, lm-format-enforcer's known rejection, benchmark rows and guard statuses. Skips per missing package | |
| [mod] | `README.md`, `requirements.txt` | optional packages, usage | |

### How each engine is driven
| | llguidance 1.9.1 | outlines-core 0.2.14 | lm-format-enforcer 0.11.3 |
|---|---|---|---|
| compile | `LLMatcher.grammar_from_json_schema(schema, overrides=...)`, then `LLMatcher(tokenizer, grammar)` (builds the parser) | `build_regex_from_schema(schema)`, then `Index(regex, vocabulary)` (regex → DFA, every token walked from every state) | `JsonSchemaParser(schema)` only; the token prefix tree is built once per tokenizer |
| per request | `deep_copy()` of the compiled matcher (copies share the lazily built lexer); `fresh=true`: a new `LLMatcher`, as vLLM does | `Guide(index)` | a new `TokenEnforcer`, as vLLM does |
| mask | `unsafe_compute_mask_ptr` writes into our array | `Guide.write_mask_into` writes into our array | `get_allowed_tokens(sequence)` with `use_bitmask=True`, then one copy (timed: `lmfe_convert_us_mean`); also consumes the previous token |
| accept | `try_consume_tokens([t])` (`consume_token` would poison the matcher on an invalid token); stop token ⇔ `is_accepting()` | `Guide.advance(t, False)`; stop token ⇔ `is_finished()` | membership in the last mask |
| vocabulary | its Hugging Face loader (`llguidance.hf.from_tokenizer`); bytes equal ours except the lone byte 0xFF token, its special-token marker. Its byte-vocabulary route needs a Python tokenizer callback inside the mask computation | `Vocabulary(eos, {bytes: ids})` from `TokenizerInfo.decoded_vocab`, special tokens left out | strings decoded from `TokenizerInfo.decoded_vocab` (identical to what its transformers integration computes; that module does not import under transformers 5.x), special tokens left out |
| JSON layout | set to ours: `item_separator=", "`, `key_separator=": "`, `whitespace_flexible=False` (default: any whitespace inside the object) | its default `[ ]?` wherever whitespace may occur: a superset of ours, the exact layout cannot be set | any whitespace, any key order |
| threads | single-threaded per matcher (its pool only batches matchers; unused) | single-threaded | single-threaded (Python) |
| caveats | with forcing (default) the mask of a forced position holds only the next canonical token; `forcing=false` gives full masks: equal to XGrammar's on 75-90% of the benchmark steps, elsewhere a subset missing a few string tokens (raw DEL, the `\/` escape, part of the `\uXXXX` escapes); `-0` is allowed | no `\uXXXX` escapes; untyped values (`{}`) are refused by the adapter because outlines-core 0.2.14 compiles them to a wrong language (the alternatives of "any value" are not grouped, so a bare `null` or number is accepted); the benchmark tool sets contain none | rejects valid calls: characters spelled with several tokens (CJK, emoji) and tokens joining an escape with the closing quote; it then offers the stop token mid-string |
