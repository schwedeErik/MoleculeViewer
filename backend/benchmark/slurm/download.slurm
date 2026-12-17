#!/bin/bash
#SBATCH --job-name=map-download
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log
# Downloads SMILES from the Hugging Face hub, canonicalises them (RDKit), drops unparseable ones and
# duplicates, computes MACCS keys: data/benchmark/cache/$DATASET_input.npz. Needs internet; if the
# compute nodes have none, run the same python line on the login node.
set -euo pipefail
source benchmark/slurm/env.sh
python -m benchmark --dataset "$DATASET" --stage download --repo-id "$REPO_ID" --column "${COLUMN:-smiles}" \
  --splits ${SPLITS:-train} --limit "${LIMIT:-0}"
