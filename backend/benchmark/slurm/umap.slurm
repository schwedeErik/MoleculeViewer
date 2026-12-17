#!/bin/bash
#SBATCH --job-name=map-umap
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.log
# Map coordinates: L2-normalised MoLFormer embeddings -> UMAP on all 768 dimensions (too large for the GPU: cuML batched, data in host memory) -> (15 neighbours, min_dist 0.1):
# data/benchmark/cache/$DATASET_umap.npy.
#
# With a GPU (submit_map.sh asks for one; UMAP_GPU=none does not): cuML from the RAPIDS environment
# $UMAP_ENV (default chemmaps-umap, see environment-umap.yml), and the job fails rather than
# silently falling back to CPU. Without a GPU: umap-learn on CPU in chemmaps-bench.
set -euo pipefail
source benchmark/slurm/env.sh
if [ -n "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}" ]; then
  conda activate "${UMAP_ENV:-chemmaps-umap}"
  nvidia-smi -L
  REQUIRE_GPU_UMAP=1 python -m benchmark.build umap --dataset "$DATASET"
else
  python -m benchmark --dataset "$DATASET" --stage umap
fi
