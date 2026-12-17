#!/bin/bash
#SBATCH --job-name=bench-score
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.log
# One array task per (ranking, seed): computes the order (cached) and scores it.
set -euo pipefail
source benchmark/slurm/env.sh
python -m benchmark --dataset "$DATASET" --stage score --task "$SLURM_ARRAY_TASK_ID" ${RANKINGS:+--rankings $RANKINGS}
