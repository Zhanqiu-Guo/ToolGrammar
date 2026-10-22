#!/usr/bin/env bash
# CPU part of the full evaluation (engine benchmarks). Run from the repo root.
set -euo pipefail
PY="${PY:-python}"
D=results/2026-10-22_full_eval
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
# request-stream grid (GPT-2), 3 repeats
$PY scripts/bench_compile.py --tokenizer gpt2 --engines cached_cpp toolgrammar_cpp_eager toolgrammar_cpp xgrammar \
    --n-tools 1 4 16 32 --overlap low medium high --complexity simple nested enum --mode static dynamic \
    --repeats 3 --out $D/compile.jsonl
$PY scripts/bench_compile.py --tokenizer llama3 --engines cached_cpp toolgrammar_cpp xgrammar \
    --n-tools 4 32 --overlap medium --complexity nested --mode static dynamic --repeats 3 --out $D/compile.jsonl
$PY scripts/bench_compile.py --tokenizer gpt2 --engines toolgrammar --n-tools 4 32 --overlap medium \
    --complexity nested --mode static dynamic --repeats 3 --out $D/compile.jsonl
# mask latency, JSON format, 3 repeats
$PY scripts/bench_mask.py --engines cached cached_cpp toolgrammar_cpp xgrammar --check-against xgrammar \
    --tokenizers gpt2 llama3 --tools demo synthetic:16:nested:medium synthetic:32:enum:low synthetic:32:simple:high \
    bfcl:multiple:32 --traces 20 --repeats 3 --out $D/mask_json.jsonl
# tag format
$PY scripts/bench_mask.py --format tags --engines cached_cpp toolgrammar_cpp xgrammar --check-against xgrammar \
    --tokenizers gpt2 llama3 --tools demo bfcl:multiple:32 --traces 20 --repeats 3 --out $D/mask_tags.jsonl
# dispatch ablation: same traces, grammar without name->arguments dispatch
$PY scripts/bench_mask.py --format undispatched --engines cached_cpp xgrammar --check-against xgrammar \
    --tokenizers gpt2 llama3 --tools demo synthetic:16:nested:medium bfcl:multiple:32 --traces 20 --repeats 3 \
    --out $D/mask_undispatched.jsonl
$PY scripts/bench_mask.py --engines cached_cpp --check-against xgrammar \
    --tokenizers gpt2 llama3 --tools demo synthetic:16:nested:medium bfcl:multiple:32 --traces 20 --repeats 3 \
    --out $D/mask_dispatched_configs.jsonl
# context-expansion ablation (Python reference engines)
$PY scripts/bench_mask.py --engines cached cached_noexp --check-against xgrammar --tokenizers gpt2 llama3 \
    --tools demo bfcl:multiple:32 --traces 20 --repeats 3 --out $D/mask_ctxexp.jsonl
echo CPU-EVAL-DONE
