#!/bin/bash
#SBATCH --job-name=map-settings
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.log
# UMAP settings for clearer clusters on a full map (benchmark/pilot_map_settings.py), CPU only.
# Ask for all 16 cores of a node also where fewer would do: smaller jobs wait days for a shared node.
# From backend/, as three jobs that wait for each other:
#
#   K=$(STAGE=knn DATASET=chembl_mf GROUPS_FILE=$PWD/groups.u8.gz sbatch --parsable benchmark/slurm/pilot_map_settings.slurm)
#   F=$(STAGE=fit DATASET=chembl_mf sbatch --parsable --dependency=afterok:$K --array=0-10%4 benchmark/slurm/pilot_map_settings.slurm)
#   STAGE=report DATASET=chembl_mf sbatch --dependency=afterany:$F benchmark/slurm/pilot_map_settings.slurm
#
# 9M molecules (PubChem) need --mem=240G in every step: neighbours about 10 min, groups 17 min,
# layouts 20 to 55 min each, map 7 min.
#
# A map without groups yet (benchmark/unranked.py) runs knn without GROUPS_FILE, then
# STAGE=groups CODE=<groups.cjs>. Only the "mild" layouts have to wait for that.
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
  groups) args+=(--code "${CODE:?groups.cjs, see pilot_map_settings.py}") ;;
  fit)
    VARIANTS=(current tight mild mild_tight mild_tight_pca push_tight mild_push_tight
      current_pca tight_pca push_tight_pca mild_push_tight_pca
      near50_tight_pca near50_mild_tight_pca)
    args+=(--variant "${VARIANT:-${VARIANTS[$SLURM_ARRAY_TASK_ID]}}") ;;
  map) args+=(--variant "${VARIANT:?}" --slug "${SLUG:?}" --name "${NAME:?}" ${ROWS:+--rows "$ROWS"}) ;;
esac
python -m benchmark.pilot_map_settings "${args[@]}"
