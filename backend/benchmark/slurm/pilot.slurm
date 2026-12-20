#!/bin/bash
#SBATCH --job-name=pilot-merged-graph
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.log
# Stage 1 of the reference-map pilot (docs/reference_map_proposal_2026-12.md, section 5): UMAP on
# MoLFormer, on ECFP and on their merged neighbour graph, on a random subsample, scored with checks
# no map is trained on. CPU only (umap-learn). Needs the dataset's --stage features and --stage embed.
#
#   cd backend && DATASET=chembl_mf sbatch benchmark/slurm/pilot.slurm
#
# N (subsample, default 200000), QUERIES (scored molecules, 20000) and REPEATS (fits per graph, 3)
# can be set the same way. Writes data/benchmark/$DATASET/pilot_merged_graph.md (+ .json).
set -euo pipefail
source benchmark/slurm/env.sh
python -m benchmark.pilot_merged_graph --dataset "${DATASET:?set DATASET, e.g. chembl_mf}" \
  --n "${N:-200000}" --queries "${QUERIES:-20000}" --repeats "${REPEATS:-3}" \
  --cpus "${SLURM_CPUS_PER_TASK:-16}"
