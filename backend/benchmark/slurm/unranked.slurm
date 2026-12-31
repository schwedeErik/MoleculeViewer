#!/bin/bash
#SBATCH --job-name=unranked
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.log
# Embeddings for a map without a ranking (benchmark/unranked.py). From backend/:
#
#   I=$(STAGE=input DATASET=pubchem9m_mf PARQUET=<file> sbatch --parsable benchmark/slurm/unranked.slurm)
#   E=$(STAGE=embed DATASET=pubchem9m_mf sbatch --parsable --dependency=afterok:$I --array=0-31%4 \
#       --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=00:40:00 benchmark/slurm/unranked.slurm)
#   STAGE=merge DATASET=pubchem9m_mf sbatch --dependency=afterok:$E benchmark/slurm/unranked.slurm
#
# While all GPUs are taken, CPU nodes can start from the other end of the list: the embed line
# without --gres and with REVERSE=1, --cpus-per-task=16, --time=04:00:00. merge then waits for both.
#
# Then pilot_map_settings.slurm: knn, groups, fit, report, map.
set -euo pipefail
source benchmark/slurm/env.sh
args=("${STAGE:?input, embed or merge}" --dataset "${DATASET:?}" --shards "${SHARDS:-32}")
case "$STAGE" in
  input) export OMP_NUM_THREADS=1; args+=(--parquet "${PARQUET:?}" --cpus "$SLURM_CPUS_PER_TASK" ${SHA256:+--sha256 "$SHA256"} ${DROP:+--drop "$DROP"}) ;;
  embed)
    nvidia-smi -L || echo "no GPU: on $SLURM_CPUS_PER_TASK cores"
    shard=$SLURM_ARRAY_TASK_ID
    [ -z "${REVERSE:-}" ] || shard=$((${SHARDS:-32} - 1 - shard))
    export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
    args+=(--shard "$shard") ;;
esac
python -m benchmark.unranked "${args[@]}"
