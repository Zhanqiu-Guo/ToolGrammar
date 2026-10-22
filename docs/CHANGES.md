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
