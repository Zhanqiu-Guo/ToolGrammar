# 2026-10-21 — Stage 1: naive engine vs. official XGrammar

`naive` = proposal configuration (2): our JSON-Schema compiler (`grammar/json_schema.py`)
+ byte-level PDA (`grammar/parser.py`); every step checks **all** vocabulary tokens
individually in Python (`grammar/naive.py`).

```
python scripts/bench_mask.py --engines naive --check-against xgrammar \
    --tokenizers gpt2 llama3 --tools demo synthetic:16:nested:high bfcl:multiple:32 --traces 3
python scripts/bench_mask.py --engines xgrammar  (same args)
```

Hardware: PSC Bridges-2 RM-shared node (CPU only, 4 threads; numbers are not
comparable with the V100-node run in `../2026-10-21_xgrammar_baseline`).
3 replayed random valid tool calls per tool set (same traces for both engines).

## Correctness

With `--check-against xgrammar`, the naive mask was compared with the official
XGrammar mask **at every step (1,010 steps in total): 0 differing tokens**,
including the BFCL tool set. All traces were accepted. The test suite adds more
coverage: `tests/test_engine_conformance.py` (bit-exact masks, GPT-2 and Llama-3,
5 tool sets including edge cases) and `tests/test_json_schema.py` (byte-level
language fuzzing: numbers, escapes, invalid UTF-8, optional/required order, anyOf, ...).

## Performance (per-step mask latency)

| Tokenizer | Tool set | #tools | naive p50 | naive mean | naive p99 | XGrammar p50 | XGrammar p99 | slowdown (mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 50K | demo | 4 | 60 ms | 327 ms | 1.00 s | 10.9 µs | 24 µs | ~22,000× |
| GPT-2 50K | synthetic nested/high | 16 | 64 ms | 277 ms | 1.01 s | 9.9 µs | 25 µs | ~22,000× |
| GPT-2 50K | BFCL multiple | 32 | 36 ms | 170 ms | 1.38 s | 8.6 µs | 32 µs | ~14,000× |
| Llama-3 128K | demo | 4 | 144 ms | 839 ms | 2.44 s | 11.8 µs | 97 µs | ~30,000× |
| Llama-3 128K | synthetic nested/high | 16 | 169 ms | 670 ms | 2.46 s | 10.7 µs | 71 µs | ~32,000× |
| Llama-3 128K | BFCL multiple | 32 | 140 ms | 482 ms | 2.54 s | 11.2 µs | 102 µs | ~24,000× |

Compile time: naive 0.6–4.6 ms (grammar construction only) vs. XGrammar 16–30 ms
(which also builds its token-mask cache).

Observations (these motivate Stage 2):

* Naive cost scales with vocabulary size (Llama-3 is ~2.5× GPT-2).
* The p99 (~1 s on GPT-2) comes from **inside strings**, where almost every token is
  valid, so every token's bytes are walked in full. Outside strings most tokens die
  on their first byte (p50 36–64 ms).
* These are exactly the tokens XGrammar's adaptive cache classifies as
  context-independent: inside a string, whether a token is valid does not depend
  on the stack.
* Part of the gap is Python vs. C++; Stage 2 should report its gain over naive
  in the same Python implementation, separately from the gap to XGrammar.

## Files

* `mask.jsonl` — raw rows (`engine` = `naive` / `xgrammar`)
