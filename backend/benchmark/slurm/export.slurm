#!/bin/bash
#SBATCH --job-name=map-export
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.log
# Writes data/maps/$DATASET/: the CSV (smiles, rank, lng, lat, embedding) and app/ (compact
# Deepscatter tiles ranked + shuffled, SMILES store, embedding store, dataset.json).
set -euo pipefail
source benchmark/slurm/env.sh
python -m benchmark --dataset "$DATASET" --stage export --name "$NAME" ${NO_CSV_EMBEDDING:+--no-csv-embedding}
