# 2026-10-21 — Stage 3: ToolGrammar (sharing, per-tool JIT, TagDispatch)

Engines (all Python except XGrammar):

| Engine | Cross-request reuse | Compile policy |
|---|---|---|
| `cached` | none (recompiles every request); Stage 2, config (3) | all positions at compile time |
| `toolgrammar_eager` | whole-grammar LRU + fragment store keyed by (position, FOLLOW) | all positions at compile time |
| **`toolgrammar`** | same as above | **JIT**: envelope at compile time, a tool's argument positions on first entry into that tool |
| `xgrammar` | XGrammar 0.2.8 compiler cache (whole grammar) | C++ |

Hardware: PSC Bridges-2 RM-shared CPU node, 4 threads. Synthetic nested tool
sets; `dynamic` = each request samples its tool set from a pool of 64 tools.
10 requests per configuration; a fresh engine per configuration (so request 1
is cold). Masks are bit-identical to XGrammar in every configuration
(`tests/test_dispatch.py`, `tests/test_engine_conformance.py`, and
`--check-against xgrammar` for the mask benchmarks below).

```
python scripts/bench_compile.py --tokenizer gpt2                     # 1/4/16/32 tools × low/high overlap × static/dynamic
python scripts/bench_compile.py --tokenizer llama3 --n-tools 4 32 --overlap high
python scripts/bench_mask.py --format tags|json --engines ... --check-against xgrammar
```

Metric: **time to first mask** (ms) = compile + first `fill_next_token_bitmask`,
i.e. the grammar latency before the first constrained token can be sampled.
"Total" adds every mask of the call, which includes the JIT work.

## 1. Warm requests (requests 2–10), GPT-2, time to first mask (ms)

| Tool set | #tools | cached | toolgrammar_eager | **toolgrammar** | XGrammar |
|---|---:|---:|---:|---:|---:|
| static, low overlap | 1 / 4 / 16 / 32 | 33 / 215 / 555 / 1072 | 0.1 / 0.3 / 1.1 / 2.3 | **0.1 / 0.3 / 1.1 / 2.3** | 0.1 / 0.3 / 1.1 / 2.2 |
| static, high overlap | 1 / 4 / 16 / 32 | 132 / 188 / 410 / 756 | 0.1 / 0.3 / 1.0 / 1.7 | **0.1 / 0.3 / 1.0 / 1.7** | 0.1 / 0.3 / 0.9 / 1.9 |
| dynamic, low overlap | 1 / 4 / 16 / 32 | 125 / 223 / 621 / 1056 | 31 / 82 / 155 / 168 | **9 / 24 / 50 / 53** | 2.3 / 5.5 / 17 / 29 |
| dynamic, high overlap | 1 / 4 / 16 / 32 | 130 / 189 / 431 / 728 | 22 / 60 / 108 / 121 | **8 / 23 / 79 / 46** | 1.9 / 4.4 / 12 / 23 |

Llama-3 (high overlap, 4 / 32 tools): static 427 / 1031 (cached) → **0.3 / 1.8** (toolgrammar) vs 0.3 / 1.9 (XGrammar);
dynamic 425 / 1032 → **25 / 48** vs 4.9 / 26.

## 2. Cold start (first request), time to first mask (ms)

| | #tools | cached | toolgrammar_eager | **toolgrammar** | XGrammar |
|---|---:|---:|---:|---:|---:|
| GPT-2, static, low overlap | 1 / 4 / 16 / 32 | 34 / 217 / 550 / 1030 | 35 / 217 / 562 / 1364 | **8 / 31 / 120 / 242** | 4.7 / 9.4 / 25 / 35 |
| GPT-2, dynamic, high overlap | 1 / 4 / 16 / 32 | 134 / 203 / 431 / 742 | 130 / 191 / 443 / 750 | **8 / 30 / 118 / 234** | 9.5 / 11 / 22 / 36 |
| Llama-3, high overlap | 4 / 32 | 379 / 959 | 385 / 975 | **32 / 251** | 22 / 38 |

## 3. Cache memory after 10 requests

| | toolgrammar store | XGrammar compiler cache |
|---|---:|---:|
| GPT-2 static, 32 tools | 120–166 KB | 1.3–1.8 MB |
| GPT-2 dynamic, 32 tools | 114–143 KB | 10–14 MB |
| Llama-3 dynamic, 32 tools | 207 KB | 12.5 MB |

## 4. Tag mode (free text + `<function=NAME>{…}</function>`), mask latency (µs)

`bench_mask.py --format tags`, 20 random tagged texts per tool set, bit-identical to XGrammar's structural tags.

| Tokenizer | Tool set | cached p50 / mean / p99 | toolgrammar p50 / mean / p99² | XGrammar p50 / mean / p99 |
|---|---|---|---|---|
| GPT-2 | demo | 51 / 96 / 305 | 51 / 368 / 482 | 13 / 15 / 26 |
| GPT-2 | BFCL (32) | 49 / 67 / 229 | 51 / 415 / 9,951 | 12 / 14 / 32 |
| Llama-3 | demo | 92 / 791 / 3,819 | 103 / 1,786 / 4,475 | 17 / 32 / 106 |
| Llama-3 | BFCL (32) | 85 / 310 / 2,334 | 85 / 1,056 / 16,456 | 14 / 20 / 69 |

² toolgrammar's mean and p99 include the per-tool JIT work, which runs during the
first mask inside each newly selected tool. Its steady state matches `cached` (p50 equal).

## Findings

1. **Cross-request reuse removes recompilation.** The Stage 2 engine recompiles
   every request: 33–1,072 ms before the first token, growing with #tools. With
   identical tool sets (static), the whole-grammar cache brings ToolGrammar to
   0.1–2.3 ms, the same as XGrammar's compiler cache.
2. **With dynamic tool sets, fragment sharing is what helps.** The whole-grammar
   cache rarely hits, so XGrammar recompiles (2–29 ms) and its cache grows to
   10–14 MB. ToolGrammar reuses the classified fragments (strings, numbers,
   shared sub-objects, tools seen before), so first mask takes 8–79 ms in
   Python, **5–20× faster than recompiling** (Stage 2) and within ~2× of C++
   XGrammar at 32 tools. Its store stays at 0.1–0.2 MB.
3. **JIT cuts cold start 3–17×** (cached/eager 34–1,364 ms → 8–252 ms) and warm
   dynamic requests 1.4–3.4× vs eager. Only the envelope is compiled up front, and
   a tool's argument grammar is classified only if the model calls that tool.
   The cost: the classification runs inside the first mask of a newly selected
   tool, which shows up as the high p99 in mask benchmarks (up to ~10 ms GPT-2,
   ~16 ms Llama-3). It is paid once per new tool per engine.
4. **Overlap matters less than expected** for synthetic tools, because the
   biggest shared fragments (string body, numbers, whitespace) are shared even
   at low overlap. Low-overlap stores are larger (e.g. 143 vs 114 KB at 32
   dynamic tools).
5. **Remaining gap to XGrammar** is the Python classification (trie DFS) at
   compile/JIT time and Python mask merging. This is the target of the planned
   C++ port.

## Files

* `compile.jsonl` — request-stream benchmark rows (cold/warm compile, first mask, total, store size)
* `mask_tags.jsonl`, `mask_json.jsonl` — mask latency in tag / JSON mode
