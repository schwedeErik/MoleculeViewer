#!/bin/bash
#SBATCH --job-name=map-settings
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.log
# UMAP settings for clearer clusters on a full map (benchmark/pilot_map_settings.py), CPU only.
# From backend/, as three jobs that wait for each other:
#
#   K=$(STAGE=knn DATASET=chembl_mf GROUPS_FILE=$PWD/groups.u8.gz sbatch --parsable benchmark/slurm/pilot_map_settings.slurm)
#   F=$(STAGE=fit DATASET=chembl_mf sbatch --parsable --dependency=afterok:$K --array=0-10%4 benchmark/slurm/pilot_map_settings.slurm)
#   STAGE=report DATASET=chembl_mf sbatch --dependency=afterany:$F benchmark/slurm/pilot_map_settings.slurm
#
# Tasks 11 and 12 use 50 neighbours: first STAGE=knn NEIGHBOURS=50 (--mem=160G), then --array=11-12.
#
# Then the chosen settings as a map of their own, next to the current one:
#
#   STAGE=map DATASET=chembl_mf VARIANT=mild_tight SLUG=chembl_mf_groups NAME="ChEMBL (MoLFormer, groups apart)" \
#     sbatch benchmark/slurm/pilot_map_settings.slurm
set -euo pipefail
source benchmark/slurm/env.sh
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
args=("${STAGE:?knn, fit, report or map}" --dataset "${DATASET:?}" --cpus "$NUMBA_NUM_THREADS")
case "$STAGE" in
  knn) args+=(--neighbours "${NEIGHBOURS:-15}" ${GROUPS_FILE:+--groups "$GROUPS_FILE"}) ;;
  fit)
    VARIANTS=(current tight mild mild_tight mild_tight_pca push_tight mild_push_tight
      current_pca tight_pca push_tight_pca mild_push_tight_pca
      near50_tight_pca near50_mild_tight_pca)
    args+=(--variant "${VARIANT:-${VARIANTS[$SLURM_ARRAY_TASK_ID]}}") ;;
  map) args+=(--variant "${VARIANT:?}" --slug "${SLUG:?}" --name "${NAME:?}") ;;
esac
python -m benchmark.pilot_map_settings "${args[@]}"
