# Sourced by every benchmark job. Adjust the module/conda lines to your cluster.
# Batch shells may not define `module`; Elwetritsch keeps Environment Modules in /usr/share/Modules.
if ! command -v module >/dev/null 2>&1 && [ -f /usr/share/Modules/init/bash ]; then
  source /usr/share/Modules/init/bash
fi
# Conda comes from a module on Elwetritsch (miniforge3); elsewhere it is usually on PATH already.
if ! command -v conda >/dev/null 2>&1 && command -v module >/dev/null 2>&1; then
  module load miniforge3/latest
fi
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
