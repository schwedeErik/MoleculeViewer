#!/bin/bash
#SBATCH --job-name=map-pack
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.log
# Packs data/maps/$DATASET/app/ into data/maps/$DATASET/$DATASET-app.tar.zst for fetch_map.sh. The
# export stage does this itself; this job is for maps exported before it did (or to repack one).
#   sbatch --export=ALL,DATASET=chembl_mf [--dependency=afterok:<export job>] benchmark/slurm/pack.slurm
set -euo pipefail
source benchmark/slurm/env.sh
python -m benchmark.build pack --dataset "$DATASET"
