#!/usr/bin/env bash
#SBATCH -p GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
# Usage (from repo root): mkdir -p logs && sbatch scripts/slurm/test_gpu.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
nvidia-smi -L
./compile_cuda.sh
./compile_core.sh
python -m pytest -v -m "gpu or not gpu" tests
