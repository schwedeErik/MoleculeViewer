#!/bin/bash
# Build a MoLFormer map from a Hugging Face SMILES set and benchmark its rankings, as chained jobs:
#
#   download (CPU) ─┬─> embed (GPU) ─┬─> rank (GPU, herding) ─┬─> export (CPU: CSV, tiles, stores)
#                   │                └─> umap (GPU, cuML) ────┤
#                   └─> features (CPU) ───────────────────────┴─> score array (CPU) -> report
#
#   bash backend/benchmark/slurm/submit_map.sh zinc       # ZINC 250k   -> slug zinc250k_mf
#   bash backend/benchmark/slurm/submit_map.sh chembl     # ChEMBL 2025 -> slug chembl_mf
#   bash backend/benchmark/slurm/submit_map.sh pubchem    # PubChem 10M -> slug pubchem10m_mf
#
# Every preset value can be overridden, e.g. the source dataset:
#   REPO_ID=<hf-dataset> COLUMN=smiles SPLITS="train" LIMIT=0 SLUG=my_mf NAME="My map" bash … custom
# Further: RANKINGS="…" (benchmark rankings; 'live' never applies here), HERD_PICKS=<n> (herding
# depth; default n/2), NO_CSV_EMBEDDING=1, BENCH=0 (map only), RANK_GPU / EMBED_GPU (default v100),
# UMAP_GPU (default v100; none = umap-learn on CPU, then raise UMAP_CPUS / UMAP_MEM), UMAP_ENV
# (the RAPIDS env, default chemmaps-umap), ARRAY_LIMIT=<k> (scoring tasks running at once; default 4, to leave the cluster to others),
# ACCOUNT=<name>, FROM=embed (resubmit from the embeddings: reuses download and features, repairs
# NaN/inf rows in cached embeddings). Then fetch locally with backend/scripts/fetch_map.sh <slug>.
set -Eeuo pipefail
PRESET="${1:?usage: $0 zinc|chembl|pubchem|custom}"
ALL_BUT_LIVE="embed_herding embed_typicality fixed tanimoto_diversity tanimoto_coverage tanimoto_herding stratified shuffled"
# Without the Tanimoto rankings, which lose to random on ZINC 250k already and cost hours of CPU per
# ranking on larger sets. Shared cluster: only what the comparison needs.
CORE="embed_herding embed_typicality fixed stratified shuffled"

case "$PRESET" in
  zinc)
    : "${REPO_ID:=edmanft/zinc250k}" "${SPLITS:=train}" "${SLUG:=zinc250k_mf}" "${NAME:=ZINC 250k (MoLFormer)}"
    : "${RANKINGS:=$ALL_BUT_LIVE}" ;;
  chembl)
    # One randomised (non-canonical) SMILES per molecule; download canonicalises them. ~2.33M molecules.
    : "${REPO_ID:=fabikru/chembl-2025-randomized-smiles-cleaned-explicit-hs}" "${SPLITS:=train test}"
    : "${SLUG:=chembl_mf}" "${NAME:=ChEMBL (MoLFormer)}" "${RANKINGS:=$CORE}"
    : "${DOWNLOAD_CPUS:=16}" "${DOWNLOAD_MEM:=32G}" "${EXPORT_MEM:=48G}"
    : "${FEATURES_TIME:=06:00:00}" "${SCORE_CPUS:=16}" "${SCORE_MEM:=64G}" "${SCORE_TIME:=24:00:00}" "${UMAP_MEM:=48G}" ;;
  pubchem)
    : "${REPO_ID:=sagawa/pubchem-10m-canonicalized}" "${SPLITS:=train validation}"
    : "${SLUG:=pubchem10m_mf}" "${NAME:=PubChem 10M (MoLFormer)}"
    # 1M herded picks (~5-6 h on a V100 in half precision); the rest follows in random order.
    : "${HERD_PICKS:=1000000}"
    # 10M × 768 float32 (31 GB) does not fit a V100: UMAP sees PCA 128 instead of all 768 dimensions.
    : "${UMAP_PCA:=128}"; export UMAP_PCA
    : "${RANKINGS:=$CORE}"
    : "${EMBED_TIME:=12:00:00}" "${EMBED_MEM:=96G}" "${RANK_TIME:=24:00:00}" "${RANK_MEM:=96G}"
    : "${DOWNLOAD_CPUS:=32}" "${DOWNLOAD_MEM:=64G}" "${UMAP_MEM:=96G}" "${UMAP_TIME:=12:00:00}" "${EXPORT_CPUS:=32}" "${EXPORT_MEM:=192G}" "${EXPORT_TIME:=24:00:00}"
    : "${FEATURES_MEM:=192G}" "${FEATURES_TIME:=08:00:00}" "${SCORE_CPUS:=32}" "${SCORE_MEM:=192G}" "${SCORE_TIME:=48:00:00}" ;;
  custom) : "${REPO_ID:?set REPO_ID}" "${SLUG:?set SLUG}" "${NAME:=$SLUG}" "${RANKINGS:=$ALL_BUT_LIVE}" ;;
  *) echo "unknown preset $PRESET (zinc|chembl|pubchem|custom)" >&2; exit 1 ;;
esac
: "${COLUMN:=smiles}" "${LIMIT:=0}" "${SPLITS:=train}"

cd "$(dirname "$0")/../.."   # backend/
mkdir -p logs
source benchmark/slurm/env.sh

EXPORTS="ALL,DATASET=$SLUG,RANKINGS=$RANKINGS,REPO_ID=$REPO_ID,COLUMN=$COLUMN,SPLITS=$SPLITS,LIMIT=$LIMIT,NAME=$NAME,HERD_PICKS=${HERD_PICKS:-},NO_CSV_EMBEDDING=${NO_CSV_EMBEDDING:-}"
BASE=(--parsable --export="$EXPORTS")
[ -n "${ACCOUNT:-}" ] && BASE+=(--account="$ACCOUNT")
gres() { [ "$1" = "any" ] && echo "--gres=gpu:1" || echo "--gres=gpu:$1:1"; }
# res <PREFIX>: --mem/--time/--cpus-per-task overrides from <PREFIX>_MEM / _TIME / _CPUS, if set.
# The job files ask for what ZINC needs (small requests start sooner); larger sets raise them here.
# Elwetritsch routes jobs with <= 8 cores to the Haswell nodes (64 GB), which refuse 64 GB and up:
# a job needing that much memory has to ask for 16+ cores, which routes it to the EPYC nodes.
res() { local m="${1}_MEM" t="${1}_TIME" c="${1}_CPUS"; [ -n "${!m:-}" ] && echo "--mem=${!m}"; [ -n "${!t:-}" ] && echo "--time=${!t}"; [ -n "${!c:-}" ] && echo "--cpus-per-task=${!c}"; true; }
SUBMITTED=()
# If any submission fails, cancel the jobs already queued, so no half chain is left behind.
rollback() {
  [ "$BASHPID" = "$$" ] || return 1   # only the main shell, not the $(sbatch) subshell
  trap - ERR
  [ ${#SUBMITTED[@]} -gt 0 ] || return 0
  echo "submission failed; cancelling the jobs already queued: ${SUBMITTED[*]}" >&2
  scancel "${SUBMITTED[@]}"
}
trap rollback ERR
# sub <sbatch args>: submits and leaves the job id in $JOB (not via $(…), which would lose SUBMITTED)
sub() { JOB=$(sbatch "${BASE[@]}" "$@"); SUBMITTED+=("$JOB"); }

# after <job ids…>: a --dependency=afterok:… option for the ids that are set (none: no option)
after() { local ids=(); for i in "$@"; do [ -n "$i" ] && ids+=("$i"); done; [ ${#ids[@]} -gt 0 ] && echo "--dependency=afterok:$(IFS=:; echo "${ids[*]}")"; true; }

# FROM=embed resubmits from the embeddings on: no download, no features (both reuse their cache).
# The embed stage then checks the cached file and repairs NaN/inf rows.
D=""; F=""
case "${FROM:-download}" in
  download) sub $(res DOWNLOAD) benchmark/slurm/download.slurm; D=$JOB ;;
  embed) ;;
  *) echo "FROM must be download or embed" >&2; exit 1 ;;
esac
sub $(res EMBED) "$(gres "${EMBED_GPU:-v100}")" $(after "$D") benchmark/slurm/embed.slurm; E=$JOB
sub $(res RANK) "$(gres "${RANK_GPU:-v100}")" $(after "$E") benchmark/slurm/rank.slurm; K=$JOB
UMAP_GRES=(); [ "${UMAP_GPU:-v100}" != "none" ] && UMAP_GRES=("$(gres "${UMAP_GPU:-v100}")")
sub $(res UMAP) ${UMAP_GRES[@]+"${UMAP_GRES[@]}"} $(after "$E") benchmark/slurm/umap.slurm; U=$JOB
sub $(res EXPORT) $(after "$K" "$U") benchmark/slurm/export.slurm; X=$JOB
echo "$SLUG from $REPO_ID [$SPLITS]"
echo "  ${D:+download $D -> }embed $E (GPU) -> rank $K (GPU) + umap $U (GPU) -> export $X"
if [ "${BENCH:-1}" = "1" ]; then
  N=$(python -m benchmark --dataset "$SLUG" --list-tasks --rankings $RANKINGS | wc -l)
  if [ -n "$D" ]; then sub $(res FEATURES) $(after "$D") benchmark/slurm/features.slurm; F=$JOB; fi
  sub $(res SCORE) $(after "$F" "$K" "$U") --array=0-$((N - 1))%"${ARRAY_LIMIT:-4}" benchmark/slurm/score.slurm; S=$JOB
  sub $(after "$S") benchmark/slurm/report.slurm; R=$JOB
  echo "  ${F:+features $F -> }score $S ($N tasks: $RANKINGS) -> report $R"
fi
echo "watch with: squeue -u $USER    logs in backend/logs/    then locally: bash backend/scripts/fetch_map.sh $SLUG"
