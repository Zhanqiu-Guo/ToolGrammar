# 2026-10-21 — Stage 2: adaptive token-mask cache

Engines (all in Python, sharing the Stage 1 compiler and parser):

| Engine | What it is |
|---|---|
| `cached` | **config (3)**: adaptive token-mask cache, every position precomputed at compile time, with context expansion |
| `cached_noexp` | ablation: no context expansion |
| `cached_lazy` | ablation: positions classified on first use instead of at compile time |
| `xgrammar` | official XGrammar 0.2.8 (C++) |

```
python scripts/bench_mask.py --engines cached cached_noexp cached_lazy xgrammar --check-against xgrammar \
    --tokenizers gpt2 llama3 --tools demo synthetic:16:nested:high synthetic:32:enum:low bfcl:multiple:32 --traces 20
```

Hardware: PSC Bridges-2 RM-shared CPU node, 4 threads (same node type as
`../2026-10-21_stage1_naive`). 20 replayed random valid tool calls per tool set.

## Correctness

Every engine's mask was compared with official XGrammar at **every step of
every run (32 runs, 28,248 steps): bit-identical**. `tests/test_engine_conformance.py`
and `tests/test_cached.py` pass.

## Per-step mask latency (µs) — p50 / mean / p99

| Tokenizer | Tool set | naive¹ | **cached** | cached_noexp | cached_lazy | XGrammar |
|---|---|---|---|---|---|---|
| GPT-2 | demo (4) | 60k / 327k / 1.0M | **48 / 85 / 219** | 50 / 165 / 608 | 53 / 537 / 662 | 12 / 14 / 25 |
| GPT-2 | synthetic nested (16) | 64k / 277k / 1.0M | **42 / 72 / 183** | 45 / 141 / 543 | 147 / 541 / 2458 | 10 / 12 / 21 |
| GPT-2 | synthetic enum (32) | — | **40 / 58 / 162** | 44 / 79 / 482 | 186 / 702 / 3921 | 11 / 13 / 32 |
| GPT-2 | BFCL multiple (32) | 36k / 170k / 1.4M | **43 / 71 / 190** | 40 / 99 / 472 | 161 / 717 / 4643 | 13 / 15 / 33 |
| Llama-3 | demo (4) | 144k / 839k / 2.4M | **75 / 388 / 1554** | 80 / 2129 / 9146 | 84 / 1653 / 1617 | 13 / 25 / 76 |
| Llama-3 | synthetic nested (16) | 169k / 670k / 2.5M | **77 / 275 / 1187** | 76 / 1563 / 8424 | 230 / 1372 / 2511 | 13 / 22 / 59 |
| Llama-3 | synthetic enum (32) | — | **69 / 108 / 974** | 73 / 320 / 7704 | 247 / 1426 / 3645 | 12 / 15 / 55 |
| Llama-3 | BFCL multiple (32) | 140k / 482k / 2.5M | **71 / 191 / 1236** | 76 / 940 / 8041 | 232 / 1652 / 3656 | 12 / 18 / 59 |

¹ From `../2026-10-21_stage1_naive` (3 traces per tool set, same node type).

## Compile time and cache size

| Tokenizer | Tool set | cached compile | positions | cache size | context-dep. tokens / position (mean / max) | no-expansion mean / max |
|---|---|---:|---:|---:|---|---|
| GPT-2 | demo | 0.59 s | 809 | 77 KB | 0.1 / 11 | 3.3 / 733 |
| GPT-2 | synthetic nested (16) | 1.03 s | 3,374 | 134 KB | 0.1 / 7 | 1.6 / 733 |
| GPT-2 | synthetic enum (32) | 1.94 s | 10,247 | 248 KB | 0.2 / 7 | 2.6 / 733 |
| GPT-2 | BFCL multiple (32) | 1.50 s | 4,663 | 399 KB | 0.0 / 11 | 1.2 / 733 |
| Llama-3 | demo | 1.28 s | 807 | 142 KB | 0.9 / 94 | 18.6 / 1,588 |
| Llama-3 | BFCL multiple (32) | 1.93 s | 4,661 | 207 KB | 0.4 / 94 | 8.6 / 2,030 |

XGrammar compiles in 11–46 ms. `cached_lazy` "compiles" in 2–13 ms because it defers the work to the first decoding steps.

## Findings

1. **The cache removes the vocabulary-wide check.** Mean mask time drops from
   170–840 ms (naive) to 58–388 µs, about **2,400–3,900×**. The median is
   40–77 µs regardless of how many tools there are.
2. **Context expansion is what makes the tail small.** Without it, tokens that
   cross a rule boundary (e.g. `"The`, `"},` at the end of a string) stay
   context-dependent and are re-checked at runtime: up to 2,030 per position on
   Llama-3, p99 ≈ 8 ms. With FOLLOW sets, at most 94 remain, and p99 drops
   **6–8×** (Llama-3) and **2.5–3×** (GPT-2).
3. **Rule inlining also matters.** Before string escapes were inlined into
   `basic_string_sub`, an escape position had 6,072 (GPT-2) / 11,242 (Llama-3)
   context-dependent tokens, because whatever follows an escape is "any string
   content". Inlining (same language) fixed it. This is an example of grammar
   structure deciding cache effectiveness.
4. **Precompute vs. lazy.** Lazy compiles in milliseconds but pays the
   classification during decoding, so its mean is 5–10× higher. This trade-off
   motivates Stage 3: compile per-tool grammars just in time, and share the
   expensive common positions (string body, numbers) across schemas so they are
   precomputed only once.
5. **Remaining gap to XGrammar (~5× at p50, ~15–20× at p99)** is Python vs.
   C++: per-configuration numpy merging of the cached sets, and Python
   re-checking of the remaining context-dependent tokens. Compile time (0.6–3 s
   vs. 11–46 ms) is the Python trie DFS. Both are candidates for a numba or C++
   port if needed.

## Files

* `mask.jsonl` — raw rows (stats include `cache_positions`, `cache_bytes`, `ctx_dep_mean/max`)
