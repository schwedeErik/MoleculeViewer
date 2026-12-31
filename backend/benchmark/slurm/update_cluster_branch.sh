#!/bin/bash
# Build the `cluster` branch: only the code the benchmark needs on the cluster, nothing else.
#
#   bash backend/benchmark/slurm/update_cluster_branch.sh          # from HEAD
#   bash backend/benchmark/slurm/update_cluster_branch.sh main     # from another ref
#   git push origin cluster
#
# The commit is written straight from the source commit's tree through a temporary index, so the
# working tree and the current branch are left alone. Each run adds one commit on top of the
# previous cluster commit, so `git pull` on the cluster is always a fast-forward. Data (input files,
# features, embeddings) is not in git; upload it with rsync (see README.md).
set -euo pipefail

SRC="${1:-HEAD}"
BRANCH="${BRANCH:-cluster}"
PATHS=(
  .gitignore
  backend/app/__init__.py
  backend/app/services/smiles_ranking.py
  backend/app/services/tanimoto_ranking.py
  backend/app/services/embedding_ranking.py
  backend/app/services/deepscatter_tiles.py
  backend/scripts/__init__.py
  backend/scripts/build_deepscatter_tiles.py
  backend/scripts/compact_deepscatter_tiles.py
  backend/scripts/build_vector_tiles.py
  backend/benchmark
)

cd "$(git rev-parse --show-toplevel)"
SRC_COMMIT=$(git rev-parse --verify "$SRC^{commit}")

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
export GIT_INDEX_FILE="$TMP/index"
git read-tree --empty
git ls-tree -r --full-tree "$SRC_COMMIT" -- "${PATHS[@]}" | git update-index --index-info
for p in "${PATHS[@]}"; do
  git ls-files --error-unmatch -- "$p" >/dev/null 2>&1 || { echo "missing in $SRC: $p" >&2; exit 1; }
done
TREE=$(git write-tree)

PARENT=$(git rev-parse -q --verify "refs/heads/$BRANCH" || true)
if [ -n "$PARENT" ] && [ "$(git rev-parse "$PARENT^{tree}")" = "$TREE" ]; then
  echo "$BRANCH is already up to date with $(git rev-parse --short "$SRC_COMMIT")"
  exit 0
fi

MSG="Cluster code from $(git rev-parse --short "$SRC_COMMIT"): $(git log -1 --format=%s "$SRC_COMMIT")"
COMMIT=$(git commit-tree "$TREE" ${PARENT:+-p "$PARENT"} -m "$MSG")
git update-ref "refs/heads/$BRANCH" "$COMMIT" ${PARENT:+"$PARENT"}
echo "$BRANCH -> $(git rev-parse --short "$COMMIT") ($(git ls-tree -r --name-only "$COMMIT" | wc -l) files)"
echo "push with: git push origin $BRANCH"
