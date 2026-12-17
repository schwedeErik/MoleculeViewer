#!/bin/bash
# Download maps built on the cluster and import them into the local app.
#
#   bash backend/scripts/fetch_map.sh zinc250k_mf chembl_mf pubchem10m_mf
#
# For each slug: the app files as one compressed archive (data/maps/<slug>/<slug>-app.tar.zst, which
# the export job writes; unpacked here into data/maps/<slug>/app/) and the benchmark report
# (data/benchmark/<slug>/), then scripts/import_map.py. The large CSV (data/maps/<slug>/csv/) stays
# on the cluster; add CSV=1 to fetch it too. ARCHIVE=0 fetches app/ file by file instead (maps
# exported before the archive existed).
#
# CLUSTER=user@host, CLUSTER_DIR (the chemmaps checkout there) and CLUSTER_DATA (its data folder:
# CHEMMAPS_DATA on the cluster if set there, e.g. on scratch) override the defaults below.
# rsync resumes interrupted downloads, so rerunning is cheap.
set -euo pipefail
: "${CLUSTER:=zeq83kyf@elwe1.rhrk.uni-kl.de}"
: "${CLUSTER_DIR:=Documents/molecule_processing/chemmaps}"
: "${CLUSTER_DATA:=$CLUSTER_DIR/data}"
[ $# -gt 0 ] || { echo "usage: $0 <slug>..." >&2; exit 1; }

cd "$(dirname "$0")/../.."   # webAPP/
PY="$PWD/backend/.venv/bin/python"
[ -x "$PY" ] || PY=python3

paths=()
for slug in "$@"; do
  if [ "${ARCHIVE:-1}" = "1" ]; then
    paths+=("$CLUSTER_DATA/./maps/$slug/$slug-app.tar.zst")
  else
    paths+=("$CLUSTER_DATA/./maps/$slug/app")
  fi
  paths+=("$CLUSTER_DATA/./benchmark/$slug")
  [ "${CSV:-0}" = "1" ] && paths+=("$CLUSTER_DATA/./maps/$slug/csv")
done
# One rsync for everything: one password prompt. --relative keeps the layout below /./ under data/
mkdir -p data
rsync -av --partial --info=progress2 --relative --exclude 'parts/' "${paths[@]/#/$CLUSTER:}" data/

# Unpack each archive over a fresh app/; the archive is removed once unpacked.
for slug in "$@"; do
  archive="data/maps/$slug/$slug-app.tar.zst"
  [ -f "$archive" ] || continue
  echo "unpacking $archive…"
  rm -rf "data/maps/$slug/app"
  "$PY" - "$archive" "data/maps/$slug" <<'PY'
import sys, tarfile
import pyarrow as pa
with pa.input_stream(sys.argv[1], compression="zstd") as stream, tarfile.open(fileobj=stream, mode="r|") as tar:
    tar.extractall(sys.argv[2], filter="data")
PY
  rm "$archive"
done

cd backend
"$PY" -m scripts.import_map "$@"
echo "restart the backend (or reload the page) to see the new datasets"
