#!/usr/bin/env bash
#SBATCH -p GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# End-to-end benchmark: MiniTorch GPT-2 on a V100, every grammar engine on the same requests.
# Usage (from repo root): mkdir -p logs && OUT=results/<run> sbatch scripts/slurm/bench.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
nvidia-smi -L
./compile_cuda.sh
./compile_core.sh
OUT="${OUT:-results/latest}"
mkdir -p "$OUT"
python scripts/profile_step.py --device cuda > "$OUT/profile_step_cuda_fused.txt"
ENGINES="${ENGINES:-none xgrammar cached naive}"
BFCL_ENGINES="${BFCL_ENGINES:-none xgrammar cached}"
python scripts/bench_e2e.py --engines $ENGINES --tools demo --n 8 --out "$OUT/e2e.jsonl"
python scripts/bench_e2e.py --engines $BFCL_ENGINES --tools bfcl:multiple --bfcl-queries --n 20 --out "$OUT/e2e.jsonl"
