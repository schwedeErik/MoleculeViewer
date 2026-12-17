#!/bin/bash
# Replace a queued (not yet running) UMAP job with the current umap.slurm on a GPU, keeping the
# chain intact: the new job waits for what the old one waited for, every pending job that waited
# for the old one now waits for the new one, then the old one is cancelled.
#
#   bash backend/benchmark/slurm/requeue_umap.sh <slug> <old umap job id>
#
# The new job is submitted on hold; release it once the cuML env exists: scontrol release <id>.
# HOLD=0 skips the hold. UMAP_GPU (default v100), UMAP_MEM / UMAP_TIME as in submit_map.sh.
set -euo pipefail
SLUG="${1:?usage: $0 <slug> <old umap job id>}"
OLD="${2:?usage: $0 <slug> <old umap job id>}"
cd "$(dirname "$0")/../.."   # backend/
mkdir -p logs
source benchmark/slurm/env.sh

STATE=$(squeue -h -j "$OLD" -o %T 2>/dev/null || true)
[ "$STATE" = "PENDING" ] || { echo "job $OLD is '${STATE:-gone}', not PENDING: nothing to replace" >&2; exit 1; }
# Dependency as squeue prints it, e.g. "afterok:26014816(unfulfilled)"; drop the status notes.
clean() { sed -E 's/\((un)?fulfilled\)//g; s/_\*//g; s/\(failed\)//g'; }
DEP=$(squeue -h -j "$OLD" -o %E | clean)

OPTS=(--parsable --export=ALL,DATASET="$SLUG" "--gres=gpu:${UMAP_GPU:-v100}:1")
[ "${HOLD:-1}" = "1" ] && OPTS+=(--hold)
[ -n "$DEP" ] && [ "$DEP" != "(null)" ] && OPTS+=(--dependency="$DEP")
[ -n "${UMAP_MEM:-}" ] && OPTS+=(--mem="$UMAP_MEM")
[ -n "${UMAP_TIME:-}" ] && OPTS+=(--time="$UMAP_TIME")
NEW=$(sbatch "${OPTS[@]}" benchmark/slurm/umap.slurm)
echo "new UMAP job $NEW (after: ${DEP:-nothing})"

# Rewire every pending job of ours that waits for the old one (array jobs appear once, by %F).
squeue -h -u "$USER" -t PENDING -o "%F %E" | sort -u | while read -r id dep; do
  case "$dep" in *"$OLD"*) ;; *) continue ;; esac
  new_dep=$(echo "$dep" | clean | sed -E "s/\b$OLD\b/$NEW/g")
  scontrol update JobId="$id" Dependency="$new_dep"
  echo "  job $id now waits for: $new_dep"
done
scancel "$OLD"
echo "cancelled the old UMAP job $OLD"
[ "${HOLD:-1}" = "1" ] && echo "release the new one when the cuML env is ready: scontrol release $NEW"
true
