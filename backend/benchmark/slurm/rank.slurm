#!/bin/bash
#SBATCH --job-name=bench-rank
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.log
# Orders that need a GPU (embed_herding, embed_typicality): whole-dataset kernel herding on the
# MoLFormer embeddings, cached in data/benchmark/cache/ so the CPU scoring array only loads them.
# Runs after the embedding job. Restartable: orders already cached are skipped.
set -euo pipefail
source benchmark/slurm/env.sh
nvidia-smi -L
python -m benchmark --dataset "$DATASET" --stage rank ${RANKINGS:+--rankings $RANKINGS}
