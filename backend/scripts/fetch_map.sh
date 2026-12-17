#!/bin/bash
# Download maps built on the cluster and import them into the local app.
#
#   bash backend/scripts/fetch_map.sh zinc250k_mf chembl_mf pubchem_mf
#
# For each slug: the app files (data/maps/<slug>/app/: compact tiles, SMILES and embedding stores)
# and the benchmark report (data/benchmark/<slug>/), then scripts/import_map.py. The large CSV
# (data/maps/<slug>/csv/) stays on the cluster; add CSV=1 to fetch it too.
#
# CLUSTER=user@host and CLUSTER_DIR (the chemmaps checkout there) override the defaults below.
# rsync resumes interrupted downloads, so rerunning is cheap.
set -euo pipefail
: "${CLUSTER:=zeq83kyf@elwe1.rhrk.uni-kl.de}"
: "${CLUSTER_DIR:=Documents/molecule_processing/chemmaps}"
[ $# -gt 0 ] || { echo "usage: $0 <slug>..." >&2; exit 1; }

cd "$(dirname "$0")/../.."   # webAPP/
PY=backend/.venv/bin/python
[ -x "$PY" ] || PY=python

paths=()
for slug in "$@"; do
  paths+=("$CLUSTER_DIR/./data/maps/$slug/app" "$CLUSTER_DIR/./data/benchmark/$slug")
  [ "${CSV:-0}" = "1" ] && paths+=("$CLUSTER_DIR/./data/maps/$slug/csv")
done
# One rsync for everything: one password prompt. --relative keeps the data/… layout below /./
rsync -av --partial --info=progress2 --relative --exclude 'parts/' "${paths[@]/#/$CLUSTER:}" ./

cd backend
"$PY" -m scripts.import_map "$@"
echo "restart the backend (or reload the page) to see the new datasets"
