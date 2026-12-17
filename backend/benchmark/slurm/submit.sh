#!/bin/bash
# Submit the whole benchmark as chained jobs:
#   features (CPU) ─────────────────────────────┐
#   embed (GPU) -> rank (GPU, embedding orders) ─┴─> scoring array (CPU) -> [ae (GPU)] -> report
#
#   DATASET=chembl13m bash backend/benchmark/slurm/submit.sh
#
# Optional: PARTITION=<name>, ACCOUNT=<name>, RANKINGS="tanimoto_coverage shuffled" (default: all),
#           GPU_PARTITION=<name> for the GPU jobs, EMBED=0 to skip the MoLFormer embedding job
#           (embeddings already uploaded), FEATURES=0 to skip the features job (features already
#           cached), AE=1 to add the autoencoder measure (GPU; off by default, see benchmark/autoencoder.py).
#           The GPU rank job is submitted whenever an embed_* ranking is selected.
#           ARRAY_LIMIT=<k> caps how many scoring tasks run at once (default 4).
#           RANK_GPU=v100 (herding) and EMBED_GPU=v100 (embedding, autoencoder) pick
#           the GPU type per job; set either to "any" to accept whatever GPU is free (see README).
#           RANK_PARTITION=<name> sends only the herding job to another partition (e.g. gpuidle for the H100).
set -euo pipefail
: "${DATASET:?set DATASET, e.g. DATASET=chembl13m}"

cd "$(dirname "$0")/../.."   # backend/
mkdir -p logs
source benchmark/slurm/env.sh
DATA="${CHEMMAPS_DATA:-../data}"

if [ ! -f "$DATA/benchmark/cache/${DATASET}_input.npz" ]; then
  echo "missing $DATA/benchmark/cache/${DATASET}_input.npz — export it locally with --stage prepare and upload it" >&2
  exit 1
fi

GOPTS_BASE=(--export=ALL,DATASET="$DATASET",RANKINGS="${RANKINGS:-}" --parsable)
[ -n "${GPU_PARTITION:-}" ] && GOPTS_BASE+=(--partition="$GPU_PARTITION")
[ -n "${ACCOUNT:-}" ] && GOPTS_BASE+=(--account="$ACCOUNT")

gres() { [ "$1" = "any" ] && echo "--gres=gpu:1" || echo "--gres=gpu:$1:1"; }
RANK_GRES=$(gres "${RANK_GPU:-v100}")
EMBED_GRES=$(gres "${EMBED_GPU:-v100}")

N=$(python -m benchmark --dataset "$DATASET" --list-tasks ${RANKINGS:+--rankings $RANKINGS} | wc -l)
OPTS=(--export=ALL,DATASET="$DATASET",RANKINGS="${RANKINGS:-}" --parsable)
[ -n "${PARTITION:-}" ] && OPTS+=(--partition="$PARTITION")
[ -n "${ACCOUNT:-}" ] && OPTS+=(--account="$ACCOUNT")

GPU_RANKINGS=$(python -m benchmark --dataset "$DATASET" --list-gpu ${RANKINGS:+--rankings $RANKINGS})

DEPS=()
if [ "${FEATURES:-1}" = "1" ]; then
  F=$(sbatch "${OPTS[@]}" benchmark/slurm/features.slurm)
  DEPS+=("afterok:$F")
  echo "features $F"
fi
RANK_DEP=()
if [ "${EMBED:-1}" = "1" ]; then
  E=$(sbatch "${GOPTS_BASE[@]}" "$EMBED_GRES" benchmark/slurm/embed.slurm)   # independent of features
  DEPS+=("afterok:$E")
  RANK_DEP=(--dependency=afterok:"$E")
  echo "embeddings $E (GPU)"
fi
if [ -n "$GPU_RANKINGS" ]; then
  if [ "${EMBED:-1}" != "1" ] && [ ! -f "$DATA/benchmark/cache/${DATASET}_molformer.npy" ]; then
    echo "EMBED=0 but $DATA/benchmark/cache/${DATASET}_molformer.npy is missing — upload it or drop EMBED=0" >&2
    exit 1
  fi
  RANK_OPTS=()
  [ -n "${RANK_PARTITION:-}" ] && RANK_OPTS=(--partition="$RANK_PARTITION")   # later --partition wins
  K=$(sbatch "${GOPTS_BASE[@]}" ${RANK_OPTS[@]+"${RANK_OPTS[@]}"} "$RANK_GRES" ${RANK_DEP[@]+"${RANK_DEP[@]}"} benchmark/slurm/rank.slurm)
  DEPS+=("afterok:$K")
  echo "GPU orders $K ($(echo $GPU_RANKINGS))"
fi
DEP_OPT=()
[ ${#DEPS[@]} -gt 0 ] && DEP_OPT=(--dependency="$(IFS=,; echo "${DEPS[*]}")")
S=$(sbatch "${OPTS[@]}" ${DEP_OPT[@]+"${DEP_OPT[@]}"} --array=0-$((N - 1))%"${ARRAY_LIMIT:-4}" benchmark/slurm/score.slurm)
if [ "${AE:-0}" = "1" ]; then
  A=$(sbatch "${GOPTS_BASE[@]}" "$EMBED_GRES" --dependency=afterok:"$S" benchmark/slurm/ae.slurm)
  R=$(sbatch "${OPTS[@]}" --dependency=afterok:"$A" benchmark/slurm/report.slurm)
  echo "scoring $S ($N tasks) -> autoencoder $A (GPU) -> report $R"
else
  R=$(sbatch "${OPTS[@]}" --dependency=afterok:"$S" benchmark/slurm/report.slurm)
  echo "scoring $S ($N tasks) -> report $R"
fi
echo "watch with: squeue -u $USER    logs in backend/logs/"
