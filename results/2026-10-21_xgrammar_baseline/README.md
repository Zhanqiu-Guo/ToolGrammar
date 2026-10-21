# 2026-10-21 — XGrammar baseline + unconstrained (no ToolGrammar engine yet)

> **These are not ToolGrammar results.** Engines `naive` / `cached` /
> `toolgrammar` (proposal configs 2–4) are not implemented yet. This run
> measures (a) the **official XGrammar 0.2.8** baseline behind our engine
> interface, and (b) config (1), unconstrained MiniTorch decoding, to validate
> the harness and set reference numbers.

Hardware: PSC Bridges-2, 1× Tesla V100-SXM2-32GB, 4 CPU threads. Commit `314f4cb` + `scripts/profile_step.py`.

## 1. Engine microbenchmark (`mask.jsonl`)

`scripts/bench_mask.py --engines xgrammar --tokenizers gpt2 llama3 --tools demo synthetic:16:nested:high bfcl:multiple:32`
replays 20 tokenized random valid tool calls per tool set (no model). Every
trace was accepted.

| Tokenizer (vocab) | Tool set | #tools | compile (ms) | mask p50 (µs) | mask mean (µs) | mask p99 (µs) | cache (KB) |
|---|---|---:|---:|---:|---:|---:|---:|
| GPT-2 (50,257) | demo | 4 | 11.8 | 6.7 | 8.3 | 14.1 | 279 |
| GPT-2 (50,257) | synthetic nested / high overlap | 16 | 14.1 | 6.8 | 8.2 | 15.0 | 643 |
| GPT-2 (50,257) | BFCL multiple | 32 | 41.5 | 6.7 | 8.3 | 15.8 | 1,203 |
| Llama-3 (128,256) | demo | 4 | 22.9 | 7.6 | 16.4 | 51.0 | 580 |
| Llama-3 (128,256) | synthetic nested / high overlap | 16 | 40.9 | 7.4 | 13.8 | 43.6 | 970 |
| Llama-3 (128,256) | BFCL multiple | 32 | 42.8 | 7.7 | 12.1 | 43.1 | 1,420 |

These are the numbers configs (2)/(3)/(4) will be compared against.

## 2. End-to-end, MiniTorch GPT-2 124M on CUDA, fused kernels (`e2e.jsonl`)

`scripts/bench_e2e.py --engines none xgrammar --tools demo --n 8` (8 requests, 4 demo tools, greedy, ≤96 new tokens).

| Config | schema-valid | tokens/s | forward (ms/step) | grammar (ms/step) | grammar share |
|---|---:|---:|---:|---:|---:|
| (1) unconstrained | 0 / 8 | 0.79 | 1259 | – | – |
| official XGrammar | **8 / 8** | 0.77 | 1268 | 0.25 | 0.02 % |

* The constraint works: unconstrained GPT-2 never produced a valid call (it copied
  schema text into the arguments, invented argument names, or never stopped). With
  XGrammar, every output passes `jsonschema` validation.
* The grammar's 0.25 ms per step includes `fill_next_token_bitmask` (~8 µs), the
  numpy `apply_bitmask_inplace` (unpacking 50K bits), and `accept_token`. Most of
  it is the numpy apply, which is an easy optimization target.
* The no-fused-kernel run was cancelled; it would only be slower.

## 3. Finding: the MiniTorch forward pass dominates (`profile_step_cuda_fused.txt`)

One decode step takes **≈1.3–1.5 s** for a 124M model, about 100× slower than
PyTorch. `scripts/profile_step.py` shows the cause: every MiniTorch CUDA op
copies its inputs host→device and the result back, and converts dtypes with
`astype`/`flatten` on the host. The weights are re-uploaded on every call:

| op (1 token) | time |
|---|---:|
| `lm_head` 768×50257 (154 MB weight) | 339 ms |
| `fc_in` 768×3072 | 23 ms |
| `q_proj` 768×768 | 8 ms |

At this speed grammar overhead is invisible end to end (0.02 %), so the
proposal's metric "end-to-end overhead relative to unconstrained" cannot tell
the configurations apart. **Before the end-to-end evaluation, MiniTorch needs
device-resident tensors**, at least for the weights and the KV cache, so that
only the logits come back to the host each step.

## Files

* `mask.jsonl` — raw engine microbenchmark rows
* `e2e.jsonl` — raw end-to-end rows
* `profile_step_cuda_fused.txt` — cProfile of one decode step + per-layer timings
