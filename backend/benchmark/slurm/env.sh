# Sourced by every benchmark job. Adjust the module/conda lines to your cluster.
# module load miniforge3      # or: module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate chemmaps-bench

# Let NumPy/BLAS use exactly the cores Slurm gave this job.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
