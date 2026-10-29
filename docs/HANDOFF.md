# Review handoff (2026-10-29)

Boyao reviewed the code, the results and the mid-term report on top of `5dcbf57`.
This file says what changed, why, and what is still open. Per-file details are in
[CHANGES.md §10](CHANGES.md#10-review-fixes-2026-10-29).

**Short version.** Every number in Tables 1–3 can be recomputed from
`results/2026-10-22_full_eval/*.jsonl`, and an adversarial review found no algorithmic
error: the (position, FOLLOW) key is exact, FOLLOW widening is sound, per-tool JIT,
TagDispatch (17 edge probes) and the C++ core's memory handling hold up, and about
1,500 extra replayed steps at positions random traces never reach gave 0 mismatches.
The changes are about how the report compares against XGrammar, plus four code bugs
that do not affect any reported number.

| Commit | What |
|---|---|
| `eb5c416` | four code fixes, each with a regression test that fails on `5dcbf57` |
| `f3fba23` | mid-term report corrections (`main.tex`, `main.pdf`), CHANGES.md |
| (this commit) | this file |

Please read the report diff (`git diff 5dcbf57 -- reports/midterm/main.tex`) and change
anything you disagree with; it is your text.

## 1. Report: corrections that change what a claim means

1. **The baseline is effectively XGrammar-2.** `xgrammar` 0.2.8 already ships TagDispatch,
   the Earley parser and the cross-grammar cache (`earley_parser.cc`, `RuleLevelCache` in
   the wheel; crossing-grammar cache since v0.1.32). It does reuse work across tool sets:
   single-threaded, compiling tool set B after A (31 of 32 tools shared) took 12.3 ms vs.
   20.4 ms fresh, while a disjoint set C still took 19.9 ms. Table 2 shows the same
   (warm 20.5 < cold 25.4 ms).
   - Old: "XGrammar's compiler cache is keyed by the whole grammar. It does not share work
     between two tool sets that differ in a single tool", "XGrammar recompiles every request".
   - New: the whole-grammar key describes the MLSys 2025 design; XGrammar-2's cross-grammar
     cache relaxes it; "XGrammar still spends 20.5 ms per request (25 ms cold; its
     cross-grammar cache saves part of the work)".
2. **Compile threads differ.** `xgrammar_backend.py` builds `GrammarCompiler` with the
   default `max_threads=8`; `core.cpp` is single-threaded. With its cache off, XGrammar
   compiles 32 tools in 23.9 ms on 1 thread vs. 11.6 ms on 4. Setup now says so; every
   compile / cold / dynamic-warm comparison favors XGrammar.
3. **Memory columns are different quantities.** Ours (`store_bytes`) counts only the int32
   token-id lists of mask entries (`Entry::nbytes`), and Stage 2's stats cover only the last
   grammar (`CppCachedEngine.stats` returns `_last`). XGrammar's `get_cache_size_bytes()` is
   its whole compiler cache. "84× smaller" is gone; the Table 2 caption defines both. A rough
   local process-RSS check gave about 2.5 MB vs. 19.4 MB (≈8×); not in the report.
4. **Where store hits come from.** Hits come from generic fragments every tool shares
   (22% hit rate even with one tool per request) and from tools recurring across requests
   (each request samples 32 of 64 tools): 22 / 61 / 83% at 1 / 16 / 32 tools. Overlap
   between different tools matters less: all 9 combinations stay within 74–85%, and low→high
   overlap adds at most ~10 points (enum 74→84%, nested +2, simple +0.4).
5. **Per-step diffing covers mask microbenchmarks only.** Only `bench_mask.py` has
   `--check-against`; 150,827 replayed steps there are bit-identical (the old text said
   ">30K" and "every reported run"). `bench_compile.py` and `bench_e2e.py` do not diff masks.
6. **Demo end to end has 4 distinct queries.** `bench_e2e.py` uses `DEMO_QUERIES[i % 4]`, so
   the 8 requests are 4 queries run twice, identical under greedy decoding; "6/8" means one
   query fails.
7. **Table 1 now includes full ToolGrammar (config 4).** `toolgrammar_cpp`: GPT-2
   2.3 / 38.5 / 1010 µs, Llama-3 2.7 / 90 / 1160 µs, compile 62 / 65 ms. Its mean and p99
   include per-tool JIT classification, which runs inside the mask call.
8. **Time to first mask favors JIT.** The report now also gives total grammar time per
   request (`warm_total_ms`): 30.5 vs. 20.7 ms at 32 dynamic tools (1.5×; first mask alone
   is 1.35×). JIT vs. eager saves 35–46% on the first mask but 0–29% over all masks.

## 2. Report: numbers and wording

| Where | Old | New | Why |
|---|---|---|---|
| §1 | 0 valid calls out of 28 requests | none of 24 distinct requests | demo queries run twice |
| §1 | 3–31 µs in C++ | 3–29 µs | full_eval means; 31 was a 10-21 single run |
| §1 | within 1.3–2.1×; 0.1–0.25 MB vs 10–15 MB | 1.1–2.0× (32 tools, 9 combinations); no memory ratio | old range held for nested/medium only; Llama-3 is 2.3× |
| §3 | max \|Δ\| = 1.4·10⁻⁴ | test tolerances: <10⁻³ CPU, <10⁻² CUDA, <5·10⁻² fused | no record of 1.4e-4 in the repo |
| Table 1 | std of mean ≤50% | up to 50% | Llama-3 Cached (C++) is 50.2% |
| RQ1 | 2,200–4,600× | 2,900–3,000× on BFCL (2,200–4,600× across tool sets) | Table 1 itself gives ~2,900–3,000× |
| RQ1 | compile 3–14× XGrammar's | 6–7× on BFCL (3–10× JSON, 6–14× tags), XGrammar multi-threaded | the old range mixed formats |
| RQ2 | 23% at 1 tool | 22% | 0.2246 |
| RQ3 | JIT saves 35–46% | scoped to nested/medium; 0–29% over all masks | item 8 |
| Dispatch | configs 3.4 vs 5.8 | 3.4 vs 5.7 | 5.747 |
| Table 3 | Naive 192.0; TG (C++) compile 12 | 191.5; 11 | 191.5, 11.47 |
| Table 3 | std <1% | tok/s <1%, ms/step <5%, compile <15% | compile std up to 14.9% |
| RQ4 | 137 ms forward; ~0.1 ms NumPy apply | ~140 ms; "most of it is the NumPy apply, the C++ fill takes a few µs" | step 0 has no forward but counts as a step; apply time is not exported |
| Setup | different seeds (different tool sets and traces) | new traces; new synthetic tool sets only in request streams | `bench_mask` calls `make_toolset` with seed 0 |
| RQ4 | BFCL 18/20 | marked single run | only rep 0 |
| Title | PDF metadata contained "[2pt]" | `\texorpdfstring` | hyperref warning |

Added: an RQ → experiment mapping (the course asks how each RQ is addressed), a bottleneck
analysis paragraph (TA advice on Ed #253, built from existing profiles), "How ToolGrammar
differs" (novelty is the TAs' first criterion), Limitations, and new remaining work
(like-for-like comparisons, GPU bitmask apply, tag-mode end to end). Still 5 pages, no
overfull boxes; every number re-derived from `results/` by two independent audits.

## 3. Code fixes (`eb5c416`)

| Where | Bug | Test |
|---|---|---|
| `vocab_trie.get_trie`, `cpp.get_vocab` | keyed by `id(tokenizer_info)`; a new `TokenizerInfo` at a reused address could get another tokenizer's trie (1 in 12 trials GPT-2 → Llama-3; the C++ matcher then allowed every id ≥ 50,272). Now dropped via `weakref.finalize` | `test_trie_cache_released_with_tokenizer_info`, `test_cpp_vocab_released_with_tokenizer_info` |
| `json_schema.py` | enum/const serialized with `json.dumps`, XGrammar uses `%.17g`, int64, compact containers, `\u007f`; `additionalProperties: true` silently closed; objects with `required`/`additionalProperties` but no `properties` accepted any object (XGrammar: `{}`); empty `enum`/`anyOf`/`type` compiled to nothing. Now matches XGrammar or raises; `additionalProperties` is in `canonical()` | 31 cases in `test_json_schema.py` (byte-level vs. XGrammar, both whitespace modes) |
| `fast_ops.matrix_multiply` | >3-D inputs with broadcast batch dims gave wrong results, e.g. `(2,3,4,5) @ (1,3,5,6)` (GPT-2 never hits this) | `tests/minitorch/test_fast_matmul.py` |
| `minitorch/nn.py` | with a GPU but no `./compile_cuda.sh`, `import minitorch` raised `OSError`, so the README's CPU test command failed at collection | checked by hand: without the `.so` files, `pytest -m "not slow"` gives 225 passed |

No benchmark workload's grammar changes (demo, synthetic and BFCL schemas are normalized),
so no reported number is affected.

## 4. Verification

- Full suite on an RTX 5080 (kernels and C++ core built): 382 tests, 349 passed,
  31 skipped, 1 xfailed, 1 failed. The failure is hw4's `test_cuda_two_grad_broadcast[lt2]`:
  Hypothesis drew 0.0 and 1.2, exactly the discontinuity of `a + 1.2 < b`.
- To reproduce: `./compile_cuda.sh && ./compile_core.sh && python -m pytest -rs`.

## 5. Open items

- **Like-for-like runs before the final (PSC):** XGrammar with `max_threads=1` next to
  the default; memory of all engines on one basis; an ablation that separates fragment
  sharing across different tools from tool recurrence (requests with disjoint tools drawn
  from one fragment pool); end to end with 8 distinct queries and the prefill token
  excluded from tokens/s.
- **Final report** needs a Team Contributions section; we should agree on it.
- Mid-term report is due Wed 2026-11-04 (PDF upload).
