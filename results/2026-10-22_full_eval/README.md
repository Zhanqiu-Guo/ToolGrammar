# 2026-10-22 — Full evaluation (proposal grid, hit rates, dispatch ablation, repeats)

Fills the gaps against the proposal's evaluation plan:

* the full workload grid: 1/4/16/32 tools × simple/nested/enum-heavy × low/medium/high overlap × static/dynamic;
* cache hit rates (store and whole-grammar cache);
* the dispatch ablation (a grammar without name → arguments dispatch);
* **3 repeats** with different seeds (different tool sets and traces) for every benchmark, reported as mean ± std.

Hardware: PSC Bridges-2. **Not the local RTX 5080 workstation of the proposal.**
CPU benchmarks ran on an RM-shared node (4 threads); end to end ran on one
V100-32GB. Every mask benchmark used `--check-against xgrammar`, and every mask
at every step was bit-identical to XGrammar 0.2.8.

Reproduce: `results/2026-10-22_full_eval/run_cpu.sh` (CPU) and
`OUT=results/2026-10-22_full_eval REPEATS=3 sbatch scripts/slurm/e2e_repeats.sh` (GPU).
Aggregate with `scripts/summarize.py` (examples below).

## 1. Mask latency (µs), JSON, BFCL 32 tools, mean ± std over 3 repeats (`mask_json.jsonl`)

`python scripts/summarize.py mask_json.jsonl --keys tokenizer tools engine --metrics mask_us_p50 mask_us_mean mask_us_p99 compile_ms`

| Tokenizer | Engine | p50 | mean | p99 | compile (ms) |
|---|---|---|---|---|---|
| GPT-2 | cached (Py) | 36.2 ± 0.8 | 58.4 ± 5.3 | 164 ± 18 | 597 ± 1 |
| GPT-2 | cached (C++) | **2.13 ± 0.05** | **3.40 ± 0.55** | **12.3 ± 2.1** | 96 ± 2 |
| GPT-2 | toolgrammar (C++)¹ | 2.26 ± 0.11 | 38.5 ± 1.8 | 1010 ± 130 | 62 ± 0.4 |
| GPT-2 | XGrammar | 3.63 ± 0.11 | 5.24 ± 0.18 | 20.0 ± 0.3 | 14 ± 1 |
| Llama-3 | cached (Py) | 62.9 ± 1.7 | 162 ± 56 | 1170 ± 230 | 765 ± 5 |
| Llama-3 | cached (C++) | **2.39 ± 0.04** | 10.8 ± 5.4 | 105 ± 24 | 123 ± 0.3 |
| Llama-3 | toolgrammar (C++)¹ | 2.66 ± 0.10 | 90.4 ± 8.0 | 1160 ± 170 | 65 ± 0.5 |
| Llama-3 | XGrammar | 4.46 ± 0.05 | **8.69 ± 1.7** | **41.5 ± 10** | 20 ± 2 |

¹ The mean and p99 include per-tool JIT classification. The other tool sets
(demo, synthetic simple/nested/enum) are in the file.

Tag format (`mask_tags.jsonl`): C++ p50 2.5–4.2 µs vs. XGrammar 3.8–5.7 µs;
C++ compile 75–435 ms vs. 10–39 ms.

Context-expansion ablation (`mask_ctxexp.jsonl`, Python): without FOLLOW sets,
p99 rises 1.17 → 7.54 ms (Llama-3, BFCL) and 0.17 → 0.47 ms (GPT-2, BFCL);
context-dependent tokens per position go from max 94 to 2,030.

## 2. Request stream, full grid (`compile.jsonl`; 864 GPT-2 rows + Llama-3 + Python subset)

`python scripts/summarize.py compile.jsonl --where tokenizer=gpt2 overlap=medium complexity=nested --keys mode n_tools engine --metrics cold_first_mask_ms warm_first_mask_ms warm_store_hit_rate store_bytes`

Time to first mask (ms), GPT-2, nested, medium overlap:

| mode | #tools | Stage 2 (cached_cpp) warm | toolgrammar_cpp cold / warm | store hit | XGrammar cold / warm | cache: TG vs XGr |
|---|---:|---:|---|---:|---|---|
| static | 1 | 11.7 | 2.9 / **0.09** | (grammar cache 100 %) | 6.4 / 0.12 | 67 KB vs 0.2 MB |
| static | 4 | 24.9 | 8.8 / **0.24** | (100 %) | 8.4 / 0.28 | 97 KB vs 0.4 MB |
| static | 16 | 69.8 | 31.1 / **0.90** | (100 %) | 15.0 / 1.00 | 116 KB vs 0.9 MB |
| static | 32 | 137 | 60.3 / **1.80** | (100 %) | 26.2 / 1.92 | 131 KB vs 1.6 MB |
| dynamic | 1 | 10.7 | 3.9 / 2.71 | 23 % | 6.7 / 1.46 | 162 KB vs 1.1 MB |
| dynamic | 4 | 24.6 | 9.7 / 7.85 | 32 % | 9.1 / 3.73 | 166 KB vs 2.5 MB |
| dynamic | 16 | 70.0 | 31.1 / 18.9 | 61 % | 14.9 / 11.3 | 172 KB vs 7.0 MB |
| dynamic | 32 | 128 | 60.7 / 27.6 | 83 % | 25.4 / 20.5 | 148 KB vs 12.5 MB |

Dynamic, 32 tools, across all 9 overlap × complexity combinations:
toolgrammar_cpp 23–40 ms (XGrammar 14–24 ms, Stage 2 105–243 ms); store hit
rate 74–85 % (lowest for enum-heavy, low-overlap tools); cache 120–169 KB vs.
10–15 MB.

JIT vs. eager (toolgrammar_cpp vs. toolgrammar_cpp_eager): cold start 60 vs.
137 ms at 32 tools (2.3×); warm dynamic 35–46 % lower across tool counts.
Python vs. C++ ToolGrammar at 32 tools (dynamic): 43.9 vs. 27.6 ms warm, with
identical hit rates (0.834).

Llama-3 (nested, medium): static 32 tools 1.76 ms (XGrammar 1.89); dynamic 32
tools 46.5 ± 36 ms (one slow repeat; XGrammar 20.5 ms), store hit rate 83 %,
225 KB vs. 13.5 MB.

## 3. Dispatch ablation (`mask_undispatched.jsonl`, `mask_dispatched_configs.jsonl`)

Undispatched grammar: `{"name": enum(all tools), "arguments": anyOf(all argument schemas)}`.

| Tool set (GPT-2) | dispatched: p50 / mean µs, configs/step | undispatched: p50 / mean µs, configs/step |
|---|---|---|
| demo (4) | 2.09 / 4.90, 2.17 | 2.21 / 5.32, 1.97 |
| synthetic nested (16) | 2.12 / 3.41, 3.46 | 2.26 / 3.55, 3.15 |
| BFCL (32) | 2.21 / 3.54, 5.75 | 2.31 / 3.45, 3.42 |

In JSON mode dispatch is not a performance mechanism: mask latency is the same,
and the dispatched `anyOf` keeps *more* configurations alive while the name is
being decoded (one branch per tool). Its value is correctness: the
undispatched grammar accepts arguments of another tool. The end-to-end effect
is in section 4.

## 4. End to end (`e2e.jsonl`, `e2e_bfcl.jsonl`)

MiniTorch GPT-2 on one V100, fused kernels, greedy, ≤96 new tokens. demo: 4 tools, 8 requests, 3 repeats (mean ± std).

`python scripts/summarize.py e2e.jsonl --keys grammar engine --metrics valid_rate tokens_per_s mask_ms_per_step mask_frac compile_ms_total`

| Grammar | Engine | valid | tok/s | grammar ms/step | share | compile total (ms) |
|---|---|---:|---|---|---|---|
| dispatched | unconstrained | 0/8 | 7.17 ± 0.05 | – | – | – |
| dispatched | naive (Py) | 8/8 | 2.97 ± 0.01 | 192 ± 0.5 | 58.3 % | 11 |
| dispatched | cached (C++) | 8/8 | 7.10 ± 0.03 | 0.127 ± 0.001 | 0.09 % | 253 ± 2 |
| dispatched | toolgrammar (Py) | 8/8 | 7.09 ± 0.02 | 0.564 ± 0.005 | 0.41 % | 29 ± 0.3 |
| dispatched | toolgrammar (C++) | 8/8 | 7.10 ± 0.03 | 0.190 ± 0.004 | 0.14 % | 11.5 ± 0.1 |
| dispatched | XGrammar | 8/8 | 7.14 ± 0.02 | 0.176 ± 0.007 | 0.13 % | 7.3 ± 1.1 |
| **undispatched** | toolgrammar (C++) | **6/8** | 7.19 ± 0.04 | 0.129 ± 0.002 | 0.10 % | 36.9 ± 0.7 |
| **undispatched** | XGrammar | **6/8** | 7.20 ± 0.04 | 0.165 ± 0.004 | 0.12 % | 6.3 ± 0.3 |

BFCL multiple, 20 requests (single run):

| Grammar | Engine | valid | finished stop / length | tok/s | compile total (ms) |
|---|---|---:|---|---:|---:|
| dispatched | unconstrained | 0/20 | 0 / 20 | 7.45 | – |
| dispatched | cached (C++) | 18/20 | 18 / 2 | 7.38 | 372 |
| dispatched | toolgrammar (C++) | 18/20 | 18 / 2 | 7.41 | 149 |
| dispatched | XGrammar | 18/20 | 18 / 2 | 7.35 | 45 |
| **undispatched** | toolgrammar (C++) | **13/20** | 17 / 3 | 7.43 | 196 |
| **undispatched** | XGrammar | **13/20** | 17 / 3 | 7.40 | 44 |

Without dispatch, GPT-2 names one tool and fills in another tool's arguments
(2/8 demo and 4 of 17 terminated BFCL outputs). The grammar allows it, so it is
valid JSON but not a valid call. With dispatch every terminated output is valid;
the remaining failures are greedy repetition loops cut off at 96 tokens.
