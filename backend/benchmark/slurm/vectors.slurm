#!/bin/bash
#SBATCH --job-name=map-vectors
#SBATCH --cpus-per-task=32
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log
# Vector files for "Show similar groups" on a map without embeddings (MACCS fingerprints from its
# SMILES store). PubChem's 9M molecules take about 5 core hours. MAP is the map folder with ranked/
# and smiles/. From backend/ (see "Vector files for the MACCS maps" in README.md):
#   sbatch --export=ALL,MAP=../data/maps/pubchem9m/app,CAP=2000 benchmark/slurm/vectors.slurm
set -euo pipefail
source benchmark/slurm/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one process per core instead
python -m scripts.build_vector_tiles "$MAP" --cap "${CAP:-1000}" --workers "$SLURM_CPUS_PER_TASK"
