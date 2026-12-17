#!/bin/bash
#SBATCH --job-name=bench-ae
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.log
# Autoencoder measure: trains one small autoencoder per (ranking, seed, k) on the GPU.
# Runs after the scoring array, so every order is already cached. Restartable: finished parts are skipped.
set -euo pipefail
source benchmark/slurm/env.sh
nvidia-smi -L
python -m benchmark --dataset "$DATASET" --stage ae ${RANKINGS:+--rankings $RANKINGS}
