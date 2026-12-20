#!/bin/bash
#SBATCH --job-name=pilot-placement
#SBATCH --array=0-5
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.log
# Stage 3b of the reference-map pilot (docs/reference_map_proposal_2026-12.md, section 5): can a
# network place unseen molecules onto the map as well as a server can? Six array tasks, one per
# set-up and reference size; each trains plain, regularised and augmented encoders, early-stopped
# on validation molecules, and scores placement of random and scaffold-split held-out molecules
# against UMAP.transform and nearest-neighbour interpolation. Needs --stage features and --stage embed.
#
#   cd backend && DATASET=chembl_mf sbatch benchmark/slurm/pilot_placement.slurm
#
# Task i runs set-up CONFIGS[i % 2] at size SIZES[i / 2]; rerun one with --array=<i>. REPEATS (2)
# and STEPS (50000) can be set like DATASET. When all six are done, merge them (seconds, no GPU):
#
#   python -m benchmark.pilot_placement --dataset chembl_mf --summarise
#
# Writes data/benchmark/$DATASET/pilot_placement/<config>_<size>.md (+ .json) and, from
# --summarise, data/benchmark/$DATASET/pilot_placement.md.
set -euo pipefail
source benchmark/slurm/env.sh
CONFIGS=(molformer intersection)
SIZES=(50000 180000 1000000)
CONFIG=${CONFIGS[$((SLURM_ARRAY_TASK_ID % 2))]}
SIZE=${SIZES[$((SLURM_ARRAY_TASK_ID / 2))]}
nvidia-smi -L
python -m benchmark.pilot_placement --dataset "${DATASET:?set DATASET, e.g. chembl_mf}" \
  --config "$CONFIG" --size "$SIZE" --repeats "${REPEATS:-2}" --steps "${STEPS:-50000}" \
  --cpus "${SLURM_CPUS_PER_TASK:-16}"
