#!/bin/bash
#SBATCH --job-name=map-umap
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.log
# Map coordinates: L2-normalised MoLFormer embeddings -> PCA 64 -> UMAP (umap-learn on CPU, or cuML
# when installed and run on a GPU): data/benchmark/cache/$DATASET_umap.npy.
set -euo pipefail
source benchmark/slurm/env.sh
python -m benchmark --dataset "$DATASET" --stage umap
