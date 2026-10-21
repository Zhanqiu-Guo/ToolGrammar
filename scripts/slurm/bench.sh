#!/usr/bin/env bash
#SBATCH -p GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Usage (from repo root): mkdir -p logs && sbatch scripts/slurm/bench.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
nvidia-smi -L
./compile_cuda.sh
mkdir -p results
python scripts/bench_mask.py --engines xgrammar --tokenizers gpt2 llama3 \
    --tools demo synthetic:16:nested:high bfcl:multiple:32 --out results/mask.jsonl
python scripts/bench_e2e.py --engines none xgrammar --tools demo --n 8 --out results/e2e.jsonl
python scripts/bench_e2e.py --engines none xgrammar --tools demo --n 8 --no-fused --out results/e2e.jsonl
