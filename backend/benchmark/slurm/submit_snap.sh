#!/bin/bash
# Stage 3c: the graph array on CPU nodes, then one training array per architecture on GPUs. Each
# training task starts as soon as its own graph task has finished (aftercorr), so the 180k tasks
# do not wait for the 1M intersection graph.
#
#   cd backend && DATASET=chembl_mf bash benchmark/slurm/submit_snap.sh
set -euo pipefail
: "${DATASET:?set DATASET, e.g. chembl_mf}"
G=$(sbatch --parsable --export=ALL,DATASET="$DATASET" benchmark/slurm/pilot_snap_graph.slurm | cut -d';' -f1)
echo "graph array $G"
for ARCH in ${ARCHS:-mlp resmlp}; do
  T=$(sbatch --parsable --dependency=aftercorr:"$G" --job-name="pilot-snap-$ARCH" \
    --export=ALL,DATASET="$DATASET",ARCH="$ARCH" benchmark/slurm/pilot_snap.slurm | cut -d';' -f1)
  echo "training array $T ($ARCH)"
done
