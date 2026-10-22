#!/usr/bin/env bash
#SBATCH -p GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# End-to-end evaluation with repeats, incl. the no-dispatch ablation.
# Usage (from repo root): mkdir -p logs && OUT=results/<run> REPEATS=3 sbatch scripts/slurm/e2e_repeats.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
nvidia-smi -L
./compile_cuda.sh
./compile_core.sh
OUT="${OUT:-results/latest}"
REPEATS="${REPEATS:-3}"
mkdir -p "$OUT"
for r in $(seq 0 $((REPEATS - 1))); do
  python scripts/bench_e2e.py --rep "$r" --engines none naive cached_cpp toolgrammar toolgrammar_cpp xgrammar \
      --tools demo --n 8 --out "$OUT/e2e.jsonl"
  python scripts/bench_e2e.py --rep "$r" --grammar undispatched --engines toolgrammar_cpp xgrammar \
      --tools demo --n 8 --out "$OUT/e2e.jsonl"
done
python scripts/bench_e2e.py --engines none cached_cpp toolgrammar_cpp xgrammar --tools bfcl:multiple \
    --bfcl-queries --n 20 --out "$OUT/e2e_bfcl.jsonl"
python scripts/bench_e2e.py --grammar undispatched --engines toolgrammar_cpp xgrammar --tools bfcl:multiple \
    --bfcl-queries --n 20 --out "$OUT/e2e_bfcl.jsonl"
