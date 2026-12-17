#!/bin/bash
#SBATCH --job-name=bench-features
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log
# Computes ECFP4, atom-pair fingerprints, scaffolds and RDKit properties once (RDKit, parallel over cores).
set -euo pipefail
source benchmark/slurm/env.sh
python -m benchmark --dataset "$DATASET" --stage features
