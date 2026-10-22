#!/usr/bin/env bash
#SBATCH -p GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# MiniTorch performance check: rebuild kernels, profile a decode step, run GPU correctness tests.
# Usage (from repo root): mkdir -p logs && sbatch scripts/slurm/perf_check.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
nvidia-smi -L
./compile_cuda.sh
./compile_core.sh
python scripts/profile_step.py --device cuda
python scripts/profile_step.py --device cuda --no-fused | grep -E "decode step|lm_head|fc_in|q_proj"
python -m pytest -q -p no:cacheprovider tests/test_gpt2.py tests/minitorch
