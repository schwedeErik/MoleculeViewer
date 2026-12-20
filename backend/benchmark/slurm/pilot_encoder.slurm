#!/bin/bash
#SBATCH --job-name=pilot-encoder
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.log
# Stages 2 and 3 of the reference-map pilot (docs/reference_map_proposal_2026-12.md, section 5): on
# the stage-1 subsample with 10% held out, umap-learn and a trained PyTorch encoder lay out the
# MoLFormer and the intersection neighbour graph, and a second network learns to place molecules
# onto umap-learn's layout; held-out molecules are placed and the novelty flag is checked. Needs the dataset's --stage features and --stage embed.
#
#   cd backend && DATASET=chembl_mf sbatch benchmark/slurm/pilot_encoder.slurm
#
# GRAPHS ("molformer intersection"), INPUTS ("molformer ecfp"), KINDS ("encoder regress"), REPEATS (2),
# STEPS (50000) and REGRESS_STEPS (10000) can be set the same way. Writes data/benchmark/$DATASET/pilot_encoder.md (+ .json).
set -euo pipefail
source benchmark/slurm/env.sh
nvidia-smi -L
# shellcheck disable=SC2086  # GRAPHS, INPUTS and KINDS are word lists
python -m benchmark.pilot_encoder --dataset "${DATASET:?set DATASET, e.g. chembl_mf}" \
  --graphs ${GRAPHS:-molformer intersection} --inputs ${INPUTS:-molformer ecfp} --kinds ${KINDS:-encoder regress} \
  --repeats "${REPEATS:-2}" --steps "${STEPS:-50000}" --regress-steps "${REGRESS_STEPS:-10000}" \
  --cpus "${SLURM_CPUS_PER_TASK:-16}"
