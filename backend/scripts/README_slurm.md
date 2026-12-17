# Building a map dataset on the cluster

One job per dataset: download SMILES → embed → rank → UMAP → a CSV plus a psql
loader. The compute node never touches the database; you load the CSV afterwards
from a machine that can reach it.

This is the **dataset build**. The ranking *benchmark* is a separate set of jobs
under `benchmark/slurm/`.

## Embeddings instead of fingerprints

`--method molformer` embeds every molecule with MoLFormer-XL (IBM, Apache-2.0,
768 dimensions) instead of computing MACCS keys. Differences that matter:

| | MACCS | MoLFormer |
|---|---|---|
| What it is | 167 hand-designed yes/no substructure questions | a transformer trained on ~1.1B molecules |
| Computed on | CPU, one molecule at a time | GPU, in batches |
| UMAP metric | euclidean | **cosine** (picked automatically) |
| Stored width | 167 | 64 after PCA (see below) |

**PCA is on by default for embeddings** (`--pca 64`). The raw 768-d vector is
stored in the CSV as a pgvector text literal, which for PubChem would be roughly
83 GB, and cuML's UMAP would not fit it on a GPU either. The first 64 components
keep most of the variance; the job prints how much. Use `--pca 0` to store the
full vector, and expect both problems.

The model is fed the canonical SMILES (what it was trained on) while the dataset
keeps your original strings.

## 1. Environment (once)

```bash
conda env create -f backend/scripts/environment.yml
conda activate molmap-build
```

If the GPU nodes have no internet, fetch the model once on a login node — the
cache lives in `$HOME`:

```bash
python -c "from app.services.molformer import MODEL, REVISION; from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True); AutoModel.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)"
```

`trust_remote_code=True` runs the model's own code from that pinned revision.

## 2. Submit

```bash
bash backend/scripts/build_dataset.sh zinc      # 250k — do this one first
bash backend/scripts/build_dataset.sh chembl    # 1.4M
PUBCHEM_REPO_ID=<dataset-id> bash backend/scripts/build_dataset.sh pubchem   # 9M
```

| Dataset | GPU | CPUs | Memory | Time limit |
|---|---|---|---|---|
| zinc | a30 | 8 | 48 G | 2 h |
| chembl | a100 | 16 | 96 G | 8 h |
| pubchem | a100 | 16 | 240 G | 24 h |

The A100 is for UMAP rather than the embedding: cuML keeps the points and the
neighbour graph on the card. Embedding runs in blocks of 250,000 and each block
is reduced as it is produced, so a full-width array is never held in memory.

Override anything per call, for example a comparison run on fingerprints:

```bash
METHOD=maccs bash backend/scripts/build_dataset.sh zinc
```

`PARTITION`, `ACCOUNT`, `PCA`, `METRIC`, `WORKERS` and `OUT_DIR` are respected too.

## 3. Load the result

```bash
rsync -av <user>@<cluster>:<path>/backend/out/ ./out/
psql "$DATABASE_URL" -f ./out/<name>_load.sql
```

Then build the map tiles as usual (`scripts/build_deepscatter_tiles.py`,
`scripts/compact_deepscatter_tiles.py`).

## Before a long run

- **PubChem has no recorded source.** ZINC and ChEMBL use the dataset ids this
  repository already builds from, but nothing here records which HuggingFace
  dataset the 9M PubChem map came from, so that one must be supplied with
  `PUBCHEM_REPO_ID`. Worth writing into `build_dataset.sh` once you know it.
- **Run `zinc` first.** It exercises the whole chain in about an hour and the
  result can be compared against the existing ZINC map.
- **Watch the first PCA line in the log.** If 64 components keep only a small
  share of the variance, raise `PCA` before spending a day on PubChem.
