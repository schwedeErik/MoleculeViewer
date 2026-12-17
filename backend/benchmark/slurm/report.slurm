#!/bin/bash
#SBATCH --job-name=bench-report
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log
# Merges all scored parts into data/benchmark/$DATASET/report.md, CSVs and figures.
set -euo pipefail
source benchmark/slurm/env.sh
python -m benchmark --dataset "$DATASET" --stage report
