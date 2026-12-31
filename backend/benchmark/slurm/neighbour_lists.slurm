#!/bin/bash
#SBATCH --job-name=near-lists
#SBATCH --cpus-per-task=16
#SBATCH --partition=epyc-256
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.log
# Lists of similar molecules for a map with millions of them (scripts/build_neighbour_lists.py), CPU only.
# Two parts for each load order of the map, then one job that puts them together. With 2.3M molecules a
# part takes 3 min and 7 GB, with 9M 11 min and 24 GB. Without the partition Slurm also tries older ones,
# which have no such node, and the job stays pending (BadConstraints). From backend/:
#
#   MAP=$CHEMMAPS_DATA/maps/chembl_mf_groups/app
#   P=$(MAP=$MAP sbatch --parsable --array=0-3 benchmark/slurm/neighbour_lists.slurm)      # a map with one load order: 0-1
#   MAP=$MAP FINISH=1 sbatch --dependency=afterok:$P benchmark/slurm/neighbour_lists.slurm
set -euo pipefail
source "${ENV_FILE:-benchmark/slurm/env.sh}"
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
if [ -n "${FINISH:-}" ]; then args=(--finish); else args=(--part "$SLURM_ARRAY_TASK_ID"); fi
python -m scripts.build_neighbour_lists "${MAP:?map folder with vectors/}" --jobs "$NUMBA_NUM_THREADS" "${args[@]}"
