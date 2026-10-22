# 2026-10-21 — End-to-end decoding after the MiniTorch performance fix

MiniTorch GPT-2 124M on 1× V100-32GB, fused kernels, resident weights, KV cache,
greedy decoding, ≤ 96 new tokens. Every engine runs on the same requests.

```
OUT=results/2026-10-21_e2e_after_minitorch_fix sbatch scripts/slurm/bench.sh
# = bench_e2e.py --engines none xgrammar cached naive --tools demo --n 8
#   bench_e2e.py --engines none xgrammar cached --tools bfcl:multiple --bfcl-queries --n 20
```

## Results

| Workload | Config | schema-valid | tok/s | forward (ms/step) | grammar (ms/step)¹ | grammar share | tokens generated |
|---|---|---:|---:|---:|---:|---:|---:|
| demo, 4 tools, 8 requests | (1) unconstrained | 0 / 8 | 6.91 | 144.6 | – | – | 768 |
| | (2) naive | 8 / 8 | **3.04** | 143.8 | **177.1** | **55 %** | 322 |
| | (3) cached (ours) | 8 / 8 | 6.78 | 143.7 | 0.21 | 0.1 % | 322 |
| | XGrammar | 8 / 8 | 6.79 | 143.5 | 0.23 | 0.2 % | 322 |
| BFCL multiple, 20 requests | (1) unconstrained | 0 / 20 | 7.20 | 138.8 | – | – | 1,920 |
| | (3) cached (ours) | 18 / 20² | 7.03 | 139.2 | 0.21 | 0.2 % | 905 |
| | XGrammar | 18 / 20² | 7.12 | 137.4 | 0.23 | 0.2 % | 905 |

¹ Includes `fill_next_token_bitmask`, `accept_token` **and** the numpy
`apply_bitmask_inplace` (~0.2 ms). The apply step dominates for both cached and
XGrammar, which is why they look equal here. Their fill costs differ ~5×
(`../2026-10-21_stage2_cached`).

² The 2 invalid outputs (BFCL #3 and #11) were **cut off by the 96-token limit**:
GPT-2 kept extending an integer array (`17, 18, 19, …` / `25, 25, 25, …`), which
the schema allows (no `maxItems`). All 18 outputs that terminated are valid. Both
engines produced the identical outputs, as expected from bit-identical masks.
`bench_e2e.py` now also records `finish_reasons`.

Decode step after the fix: 144 ms in the end-to-end loop, 178 ms in `profile_step.py`
(longer context); 1,509 ms before. See `profile_step_cuda_fused.txt` and
`docs/CHANGES.md` §4.

## Findings

1. **The constraint is necessary.** Unconstrained GPT-2 produced 0 valid calls
   in 28 requests and always ran to the token limit. Constrained decoding is valid
   whenever it terminates, and it stops as soon as the call is complete, so it
   generates **2.1–2.4× fewer tokens per request**.
2. **Naive matching halves throughput** (6.9 → 3.0 tok/s): its 177 ms mask per
   step exceeds the model's 144 ms forward pass.
3. **The adaptive cache makes grammar overhead negligible** (0.1–0.2 % of a
   step), the same as official XGrammar. At this model speed, the ~5× difference
   in mask fill time between our Python cache and XGrammar's C++ is invisible end
   to end.
4. **Compile time is now the visible cost.** `cached` recompiles the tool set for
   every request: 3.5 s for 8 demo requests (0.44 s each) and 5.6 s for 20 BFCL
   requests. XGrammar takes 10–45 ms in total because its compiler caches
   grammars across requests. This is exactly what Stage 3 (lazy per-tool
   compilation, cross-schema / cross-request cache) addresses.

## Files

* `e2e.jsonl` — raw rows
* `profile_step_cuda_fused.txt` — cProfile of one decode step after the fix
