#!/bin/bash
#SBATCH --job-name=molmap-build
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.log
#
# Build a map dataset end to end: download SMILES -> embed -> rank -> UMAP ->
# CSV + psql loader. Submit through build_dataset.sh, which sets the variables
# and picks the resources for the dataset size.
#
# The A100 is for UMAP: cuML holds the points on the GPU, and PubChem needs
# ~2.3 GB at 64 dimensions plus the neighbour graph. Embedding itself would be
# happy on a smaller card.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
cd backend 2>/dev/null || true
mkdir -p logs
source benchmark/slurm/env.sh   # module load nvidia/latest + conda activate
nvidia-smi -L

python -m scripts.build_map_dataset \
  --repo-id "$REPO_ID" \
  --column "${COLUMN:-smiles}" \
  --limit "$LIMIT" \
  --method "${METHOD:-molformer}" \
  ${PCA:+--pca "$PCA"} \
  ${METRIC:+--metric "$METRIC"} \
  --out-dir "${OUT_DIR:-./out}" \
  --name "$NAME" \
  --dataset-slug "${SLUG:-$NAME}" \
  --dataset-name "${DATASET_NAME:-$NAME}" \
  ${WORKERS:+--workers "$WORKERS"}

echo
echo "Fetch the output, then load it on a machine that can reach the database:"
echo "  rsync -av <user>@<cluster>:$(pwd)/${OUT_DIR:-./out}/ ./out/"
echo "  psql \"\$DATABASE_URL\" -f ./out/${NAME}_load.sql"
