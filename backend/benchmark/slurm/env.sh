# Sourced by every benchmark job. Adjust the module/conda lines to your cluster.
# Batch shells may not define `module`; Elwetritsch keeps Environment Modules in /usr/share/Modules.
if ! command -v module >/dev/null 2>&1 && [ -f /usr/share/Modules/init/bash ]; then
  source /usr/share/Modules/init/bash
fi
# Conda comes from a module on Elwetritsch (miniforge3); elsewhere it is usually on PATH already.
if ! command -v conda >/dev/null 2>&1 && command -v module >/dev/null 2>&1; then
  module load miniforge3/latest
fi
# No CUDA module needed: the PyTorch wheels bring their own CUDA runtime. (Elwetritsch's docs name
# nvidia/latest, but that module does not exist there.)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate chemmaps-bench

# Data outside the checkout, e.g. on scratch: home quotas are too small for 10M embeddings.
# Set it here once (or export it before submitting): export CHEMMAPS_DATA=/path/to/scratch/chemmaps-data
[ -f "$HOME/.chemmaps_data" ] && export CHEMMAPS_DATA="$(cat "$HOME/.chemmaps_data")"

# Let NumPy/BLAS use exactly the cores Slurm gave this job.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
