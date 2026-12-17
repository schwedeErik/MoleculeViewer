#!/bin/bash
# Submit a map-dataset build. One dataset per call:
#
#   bash backend/scripts/build_dataset.sh chembl
#   bash backend/scripts/build_dataset.sh pubchem
#   bash backend/scripts/build_dataset.sh zinc      # small, for a dry run first
#
# Override anything per call, e.g.  METHOD=maccs bash ... chembl
# Resources follow the dataset; see the table in scripts/README_slurm.md.
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

case "${1:-}" in
  zinc)
    REPO_ID=edmanft/zinc250k LIMIT=250000 NAME=zinc250k_molformer SLUG=zinc250k_mf \
    DATASET_NAME="ZINC 250k (MoLFormer)" MEM=48G TIME=02:00:00 CPUS=8 GPU=a30 ;;
  chembl)
    REPO_ID=fabikru/chembl-2025-randomized-smiles-cleaned-explicit-hs LIMIT=1400000 \
    NAME=chembl13m_molformer SLUG=chembl13m_mf DATASET_NAME="ChEMBL (MoLFormer)" \
    MEM=96G TIME=08:00:00 CPUS=16 GPU=a100 ;;
  pubchem)
    # UNVERIFIED: the repo id the current PubChem map was built from is not
    # recorded anywhere in this repository. Set PUBCHEM_REPO_ID to the real one
    # (or edit this line) before submitting — check the dataset card first.
    REPO_ID="${PUBCHEM_REPO_ID:?set PUBCHEM_REPO_ID to the HuggingFace dataset id for PubChem}" \
    LIMIT=9000000 \
    NAME=pubchem9m_molformer SLUG=pubchem9m_mf DATASET_NAME="PubChem (MoLFormer)" \
    MEM=240G TIME=24:00:00 CPUS=16 GPU=a100 ;;
  *)
    echo "usage: $0 {zinc|chembl|pubchem}" >&2; exit 1 ;;
esac

# zinc and chembl use the ids this repository already builds from
# (see scripts/build_map_dataset.py and scripts/embed_maccs_local.py).
: "${COLUMN:=smiles}"
: "${METHOD:=molformer}"
: "${OUT_DIR:=./out}"

mkdir -p backend/logs
sbatch \
  --job-name="molmap-${1}" \
  --gres=gpu:"${GPU}":1 \
  --cpus-per-task="$CPUS" \
  --mem="$MEM" \
  --time="$TIME" \
  ${PARTITION:+--partition="$PARTITION"} \
  ${ACCOUNT:+--account="$ACCOUNT"} \
  --export=ALL,REPO_ID="$REPO_ID",COLUMN="$COLUMN",LIMIT="$LIMIT",METHOD="$METHOD",NAME="$NAME",SLUG="$SLUG",DATASET_NAME="$DATASET_NAME",OUT_DIR="$OUT_DIR",PCA="${PCA:-}",METRIC="${METRIC:-}",WORKERS="${WORKERS:-$CPUS}" \
  backend/scripts/build_dataset.slurm

echo "watch with: squeue -u $USER     logs in backend/logs/"
