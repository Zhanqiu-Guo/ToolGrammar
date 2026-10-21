# Source on a PSC Bridges-2 GPU node: `source scripts/slurm/env.sh`
module load cuda/12.4.0
VENV="${TOOLGRAMMAR_VENV:-$HOME/11868/llmsys_hw3/.venv}"
source "$VENV/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export NUMBA_NUM_THREADS="$OMP_NUM_THREADS"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
