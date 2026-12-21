#!/bin/bash
#SBATCH --job-name=pilot-snap-graph
#SBATCH --array=0-3
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.log
# Stage 3c of the reference-map pilot, first half: umap-learn's graph, layout and UMAP.transform
# placements on the stage-3b reference molecules, cached for the training tasks. CPU only; the 1M
# intersection graph takes about 4 h. Submit both halves with benchmark/slurm/submit_snap.sh.
# Task i builds set-up CONFIGS[i % 2] at size SIZES[i / 2], the same mapping as pilot_snap.slurm.
set -euo pipefail
source benchmark/slurm/env.sh
CONFIGS=(molformer intersection)
SIZES=(180000 1000000)
python -m benchmark.pilot_snap --dataset "${DATASET:?set DATASET, e.g. chembl_mf}" --stage graph \
  --config "${CONFIGS[$((SLURM_ARRAY_TASK_ID % 2))]}" --size "${SIZES[$((SLURM_ARRAY_TASK_ID / 2))]}" \
  --cpus "${SLURM_CPUS_PER_TASK:-16}"
