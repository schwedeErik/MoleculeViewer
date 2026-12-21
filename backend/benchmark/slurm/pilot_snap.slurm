#!/bin/bash
#SBATCH --job-name=pilot-snap
#SBATCH --array=0-3
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.log
# Stage 3c of the reference-map pilot, second half: train one architecture (ARCH: mlp or resmlp)
# for as long as umap-learn's 200 epochs on a cached graph, then score the network alone, snapping
# to the most similar molecule within the region it picks, and server placement. Task i uses the
# graph of pilot_snap_graph.slurm task i. Submit both halves with benchmark/slurm/submit_snap.sh;
# when all training tasks are done, merge them (seconds, no GPU):
#
#   python -m benchmark.pilot_snap --dataset chembl_mf --summarise
set -euo pipefail
source benchmark/slurm/env.sh
CONFIGS=(molformer intersection)
SIZES=(180000 1000000)
nvidia-smi -L
python -m benchmark.pilot_snap --dataset "${DATASET:?set DATASET, e.g. chembl_mf}" --stage train \
  --config "${CONFIGS[$((SLURM_ARRAY_TASK_ID % 2))]}" --size "${SIZES[$((SLURM_ARRAY_TASK_ID / 2))]}" \
  --arch "${ARCH:?set ARCH to mlp or resmlp}" --repeats "${REPEATS:-1}" --epochs "${EPOCHS:-200}" \
  --cpus "${SLURM_CPUS_PER_TASK:-16}"
