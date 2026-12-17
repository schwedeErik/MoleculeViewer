#!/bin/bash
# Submit the whole benchmark as three chained jobs: features -> scoring array -> report.
#
#   DATASET=chembl13m bash backend/benchmark/slurm/submit.sh
#
# Optional: PARTITION=<name>, ACCOUNT=<name>, RANKINGS="tanimoto_coverage shuffled" (default: all),
#           GPU_PARTITION=<name> for the GPU jobs, EMBED=0 to skip the MoLFormer embedding job, AE=1 to add the autoencoder measure (GPU; off by default, see benchmark/autoencoder.py).
set -euo pipefail
: "${DATASET:?set DATASET, e.g. DATASET=chembl13m}"

cd "$(dirname "$0")/../.."   # backend/
mkdir -p logs
source benchmark/slurm/env.sh

if [ ! -f "../data/benchmark/cache/${DATASET}_input.npz" ]; then
  echo "missing ../data/benchmark/cache/${DATASET}_input.npz — export it locally with --stage prepare and upload it" >&2
  exit 1
fi

GOPTS_BASE=(--export=ALL,DATASET="$DATASET",RANKINGS="${RANKINGS:-}" --parsable)
[ -n "${GPU_PARTITION:-}" ] && GOPTS_BASE+=(--partition="$GPU_PARTITION")
[ -n "${ACCOUNT:-}" ] && GOPTS_BASE+=(--account="$ACCOUNT")

N=$(python -m benchmark --dataset "$DATASET" --list-tasks ${RANKINGS:+--rankings $RANKINGS} | wc -l)
OPTS=(--export=ALL,DATASET="$DATASET",RANKINGS="${RANKINGS:-}" --parsable)
[ -n "${PARTITION:-}" ] && OPTS+=(--partition="$PARTITION")
[ -n "${ACCOUNT:-}" ] && OPTS+=(--account="$ACCOUNT")

F=$(sbatch "${OPTS[@]}" benchmark/slurm/features.slurm)
DEPS="afterok:$F"
if [ "${EMBED:-1}" = "1" ]; then
  E=$(sbatch "${GOPTS_BASE[@]}" benchmark/slurm/embed.slurm)   # independent of features
  DEPS="$DEPS,afterok:$E"
  echo "embeddings $E (GPU)"
fi
S=$(sbatch "${OPTS[@]}" --dependency="$DEPS" --array=0-$((N - 1)) benchmark/slurm/score.slurm)
if [ "${AE:-0}" = "1" ]; then
  A=$(sbatch "${GOPTS_BASE[@]}" --dependency=afterok:"$S" benchmark/slurm/ae.slurm)
  R=$(sbatch "${OPTS[@]}" --dependency=afterok:"$A" benchmark/slurm/report.slurm)
  echo "features $F -> scoring $S ($N tasks) -> autoencoder $A (GPU) -> report $R"
else
  R=$(sbatch "${OPTS[@]}" --dependency=afterok:"$S" benchmark/slurm/report.slurm)
  echo "features $F -> scoring $S ($N tasks) -> report $R"
fi
echo "watch with: squeue -u $USER    logs in backend/logs/"
