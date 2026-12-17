# Sourced by every benchmark job. Adjust the module/conda lines to your cluster.
# module load miniforge3      # or: module load anaconda3
# Elwetritsch (RPTU) wants this module loaded before a job uses a GPU; harmless elsewhere.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && command -v module >/dev/null 2>&1; then
  module load nvidia/latest || true
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate chemmaps-bench

# Let NumPy/BLAS use exactly the cores Slurm gave this job.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
