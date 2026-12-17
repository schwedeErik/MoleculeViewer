#!/bin/bash
#SBATCH --job-name=bench-embed
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log
# MoLFormer-XL embeddings: one 768-d vector per molecule, cached in data/benchmark/cache/.
# Needs the model from the Hugging Face hub — pre-download it on a login node if the GPU nodes
# have no internet (see benchmark/slurm/README.md).
set -euo pipefail
source benchmark/slurm/env.sh
nvidia-smi -L
python -m benchmark --dataset "$DATASET" --stage embed
