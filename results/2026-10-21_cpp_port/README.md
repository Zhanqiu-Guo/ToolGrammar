# 2026-10-21 — C++ core (`cached_cpp`, `toolgrammar_cpp`)

The C++ core (`toolgrammar/csrc/core.cpp`) ports the parser, trie
classification, mask store and matcher. The Python engines are the reference.
Every run below used `--check-against xgrammar`: every mask at every step is
bit-identical to official XGrammar 0.2.8. `tests/test_cpp.py` also checks
C++ == Python.

Hardware: PSC Bridges-2 RM-shared CPU node, 4 threads (engine benchmarks); one
V100-32GB (end to end). Unlike earlier runs, the XGrammar adapter now caches its
torch view of the bitmask, so XGrammar's numbers no longer include
`torch.from_numpy` overhead.

## 1. Mask latency (µs, p50 / mean / p99) and compile time (`mask_json.jsonl`, `mask_tags.jsonl`)

JSON format, 20 replayed tool calls per tool set:

| Tokenizer | Tool set | cached (Py) | **cached (C++)** | toolgrammar (C++)¹ | XGrammar | compile Py / C++ / TG-C++ / XGr (ms) |
|---|---|---|---|---|---|---|
| GPT-2 | demo (4) | 41 / 77 / 212 | **2.3 / 5.5 / 17.7** | 2.3 / 25 / 22 | 4.2 / 5.9 / 16.7 | 196 / 26 / 9.5 / 11 |
| GPT-2 | BFCL (32) | 39 / 66 / 187 | **2.3 / 3.8 / 13.5** | 2.4 / 44 / 1288 | 4.2 / 6.0 / 22.4 | 699 / 110 / 69 / 31 |
| Llama-3 | demo (4) | 72 / 402 / 1618 | **2.6 / 31 / 140** | 2.7 / 115 / 225 | 5.0 / 16.4 / 60 | 382 / 63 / 10 / 15 |
| Llama-3 | BFCL (32) | 68 / 191 / 1192 | **2.6 / 12.9 / 116** | 2.8 / 110 / 1500 | 5.1 / 10.6 / 49 | 900 / 151 / 74 / 38 |

Tag format (free text + `<function=NAME>{…}</function>`):

| Tokenizer | Tool set | cached (Py) | **cached (C++)** | XGrammar | compile Py / C++ / XGr (ms) |
|---|---|---|---|---|---|
| GPT-2 | demo | 47 / 91 / 290 | **2.7 / 6.4 / 22.6** | 4.2 / 5.9 / 17.1 | 931 / 76 / 17 |
| GPT-2 | BFCL (32) | 46 / 61 / 197 | **2.6 / 3.8 / 15.2** | 4.2 / 5.3 / 17.4 | 1489 / 176 / 33 |
| Llama-3 | demo | 82 / 728 / 3465 | **3.7 / 54 / 258** | 6.2 / 19.1 / 81 | 2672 / 419 / 27 |
| Llama-3 | BFCL (32) | 81 / 294 / 2204 | **3.7 / 22 / 189** | 6.2 / 11.2 / 56 | 3378 / 533 / 44 |

¹ `toolgrammar_cpp` compiles with per-tool JIT, so its mean and p99 include the
classification of each newly selected tool. Its steady state equals `cached_cpp`.

## 2. Request stream (`compile.jsonl`, `scripts/bench_compile.py`)

Time to first mask (compile + first mask, ms). Cold = request 1, warm = mean of
requests 2–10. GPT-2, 32 tools, high overlap (full grid in `compile.jsonl`, incl. Llama-3):

| Engine | static cold | static warm | dynamic cold | dynamic warm | cache after 10 req. (dynamic) |
|---|---:|---:|---:|---:|---:|
| `cached_cpp` (Stage 2, no reuse) | 124 | 122 | 125 | 121 | 163 KB |
| `toolgrammar_cpp_eager` | 128 | 1.6 | 133 | 33.0 | 277 KB |
| **`toolgrammar_cpp`** (JIT) | 60 | 1.6 | 62 | **26.9** | **114 KB** |
| `toolgrammar` (Python, JIT) | 234 | 1.8 | 235 | 46.4 | 114 KB |
| XGrammar | 33 | 1.9 | 36 | 22.9 | 10.4 MB |

Llama-3 dynamic, 32 tools: `toolgrammar_cpp` 28.0 ms warm (207 KB) vs. XGrammar 23.8 ms (12.5 MB).

## 3. End to end (`e2e.jsonl`), MiniTorch GPT-2 on V100, fused kernels

demo, 4 tools, 8 requests, greedy, ≤96 new tokens:

| Config | valid | tok/s | grammar ms/step | share of step | compile total (ms) |
|---|---:|---:|---:|---:|---:|
| unconstrained | 0/8 | 7.12 | – | – | – |
| naive (Py) | 8/8 | 2.94 | 192.3 | 57.9 % | 11 |
| cached (Py) | 8/8 | 7.00 | 0.21 | 0.15 % | 1374 |
| cached (C++) | 8/8 | 7.05 | 0.13 | 0.09 % | 257 |
| toolgrammar (Py) | 8/8 | 7.01 | 0.61 | 0.44 % | 30 |
| toolgrammar (C++) | 8/8 | 7.03 | 0.19 | 0.14 % | 12 |
| XGrammar | 8/8 | 7.03 | 0.19 | 0.14 % | 9 |

"grammar ms/step" includes ~0.1 ms of NumPy `apply_bitmask_inplace`, common to all engines.

BFCL multiple, 20 requests (each with its own tool list), greedy, ≤96 new tokens:

| Config | valid | finished (stop / length) | tok/s | grammar ms/step | compile total (ms) |
|---|---:|---|---:|---:|---:|
| unconstrained | 0/20 | 0 / 20 | 7.37 | – | – |
| cached (C++) | 18/20 | 18 / 2 | 7.27 | 0.13 | 375 |
| toolgrammar (C++) | 18/20 | 18 / 2 | 7.31 | 0.19 | 154 |
| XGrammar | 18/20 | 18 / 2 | 7.27 | 0.17 | 42 |

All engines produce identical outputs. The 2 invalid outputs are the known greedy
GPT-2 repetition loops inside an unbounded integer array, cut off at 96 tokens
(see `../2026-10-21_e2e_after_minitorch_fix`). Every output that terminated is valid.

## Findings

1. **Mask latency.** The C++ cache is 13–28× faster than the Python cache
   (mean / p50). Its median is 1.6–2.0× below XGrammar's and its mean comparable
   on GPT-2. The Llama-3 tail is still 2.3–3.4× XGrammar's, because more
   context-dependent tokens are re-checked.
2. **Compile time is the remaining gap.** C++ classification is 2.4–15× slower
   than XGrammar's compile, especially in tag mode on Llama-3 (free-text
   positions walk the whole 128K-token trie once per trigger-automaton state).
3. **Cross-request reuse + JIT in C++:** with dynamic tool sets, warm time to
   first mask is within 1.2–1.9× of XGrammar while keeping a 60–100× smaller
   cache. JIT halves cold start vs. eager.
4. **End to end** everything except naive is within noise of unconstrained
   throughput; the visible grammar cost is per-request compilation, which
   Stage 3 reduces from 1.4 s (Python, Stage 2) to 12 ms (C++, Stage 3).

## Files

`mask_json.jsonl`, `mask_tags.jsonl`, `compile.jsonl`, `e2e.jsonl`, `profile_step_cuda_fused.txt`
