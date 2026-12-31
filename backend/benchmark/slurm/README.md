# Running the ranking benchmark on a Slurm cluster

There are two entry points:

- **`submit_map.sh`** builds a whole map from a Hugging Face SMILES set — download, MoLFormer
  embeddings, herding ranks, UMAP, CSV, compact Deepscatter tiles with SMILES and embedding stores —
  and benchmarks its rankings. No database anywhere. See [Building maps](#building-maps) below.
- **`submit.sh`** benchmarks a dataset exported from your Postgres (sections 1–5).

## Building maps

```
download (CPU) ─┬─> embed (GPU) ─┬─> rank (GPU, herding) ─┬─> export (CPU: CSV, tiles, stores)
                │                └─> umap (GPU, cuML) ────┤
                └─> features (CPU) ───────────────────────┴─> score array (CPU) -> report
```

**Storage first.** Embeddings and CSVs are large (PubChem: 31 GB of embeddings, ~80 GB of CSV), more
than a 100 GB home quota holds. Put the data on scratch once; every job reads it from there:

```bash
echo /path/to/scratch/chemmaps-data > ~/.chemmaps_data   # env.sh exports it as CHEMMAPS_DATA
```

Locally, `fetch_map.sh` then needs the same folder: `CLUSTER_DATA=/path/to/scratch/chemmaps-data`.

On the cluster, from the `chemmaps` checkout (after `git pull`; the first time after these jobs were
added, also `conda env update -n chemmaps-bench -f backend/benchmark/slurm/environment.yml`, and once
`conda env create -f backend/benchmark/slurm/environment-umap.yml` for GPU UMAP):

```bash
bash backend/benchmark/slurm/submit_map.sh zinc      # edmanft/zinc250k            -> zinc250k_mf
bash backend/benchmark/slurm/submit_map.sh chembl    # fabikru/chembl-2025-…       -> chembl_mf
bash backend/benchmark/slurm/submit_map.sh pubchem   # sagawa/pubchem-10m-…, 10M   -> pubchem10m_mf
```

The Hugging Face source is a setting of the job: `REPO_ID`, `COLUMN`, `SPLITS`, `LIMIT` override
the preset, and `custom` builds any other set (`REPO_ID=… SLUG=… NAME=… … submit_map.sh custom`).

| Stage | What it does |
|---|---|
| download | downloads the SMILES, canonicalises them with RDKit, drops unparseable ones and duplicates (the log reports both), computes MACCS keys |
| embed | MoLFormer-XL, one 768-d vector per molecule, written straight to disk |
| rank | whole-dataset kernel herding: rank 1 = most representative. Herds n/2 picks, the rest follows randomly; PubChem herds 1M (`HERD_PICKS`), in half precision on the V100 |
| umap | L2-normalised embeddings → UMAP on all 768 dimensions; data too large for the GPU (PubChem 31 GB, ChEMBL 7 GB on a 16 GB card) runs cuML batched: the data stays in host memory and the neighbour graph is built in as few clusters as the GPU memory allows (`UMAP_PCA=<k>` reduces first) → (15 neighbours, min_dist 0.1) with cuML on a V100, in the separate RAPIDS env `chemmaps-umap` (`environment-umap.yml`); `UMAP_GPU=none` runs umap-learn on CPU instead |
| export | `data/maps/<slug>/csv/<slug>.csv` (smiles, rank, lng, lat, embedding) and `data/maps/<slug>/app/`: compact tiles (`ranked/`, `shuffled/`), SMILES store, embedding store (float16 by rank), `dataset.json`; then `app/` packed into one file, `data/maps/<slug>/<slug>-app.tar.zst`, for the download (`python -m benchmark.build pack --dataset <slug>` repacks it) |
| features, score, report | the benchmark on the same data, without `live` (it only exists for database exports); ChEMBL and PubChem also without the Tanimoto rankings |

Scoring runs at most 4 tasks at once (`ARRAY_LIMIT`), to leave the shared cluster to others; the
ChEMBL and PubChem presets skip the Tanimoto rankings for the same reason (`RANKINGS` overrides).
`BENCH=0` builds the map only; `NO_CSV_EMBEDDING=1` writes the CSV without embeddings (PubChem's
CSV with them is roughly 80 GB — check your quota with `quota -s` first).

**Locally**, fetch and import (one password prompt; downloads the packed `app/` as a single file,
unpacks it, and fetches the report; `ARCHIVE=0` fetches `app/` file by file instead):

```bash
bash backend/scripts/fetch_map.sh zinc250k_mf chembl_mf pubchem10m_mf
```

The maps appear in the app as datasets of their own (restart the backend once after updating it,
so it serves the SMILES and embedding stores). Sizes to expect for `app/`: ZINC ~0.5 GB, ChEMBL
~3 GB, PubChem ~17 GB (most of it the embedding store).

### Vector files for the MACCS maps

"Show similar groups" needs small vector files next to a map's tiles. Maps with embeddings and the
smaller MACCS maps are quick to do locally (`python -m scripts.build_vector_tiles <map folder>`).
PubChem's 9M fingerprints take about 5 core hours, so they run here (locally, `--rows 1000000`
covers the first million, which is enough unless you zoom in far). Upload the map (about 210 MB)
from `webAPP/`, with the code updated as in section 2:

```bash
rsync -a --mkpath frontend/public/deepscatter/pubchem9m/{ranked,smiles} user@cluster:chemmaps/data/maps/pubchem9m/app/
```

On the cluster, from `chemmaps/backend/`:

```bash
mkdir -p logs && sbatch --export=ALL,MAP=../data/maps/pubchem9m/app,CAP=2000 benchmark/slurm/vectors.slurm
```

Then locally, the vector files (about 240 MB) and the manifest that points to them:

```bash
rsync -a user@cluster:chemmaps/data/maps/pubchem9m/app/{vectors,ranked} frontend/public/deepscatter/pubchem9m/
```

The cluster needs no database: everything the benchmark reads from Postgres is
exported locally into one file, `data/benchmark/cache/<dataset>_input.npz`.

## 1. Locally: export the input file

From `webAPP/backend/`, with the database running:

```bash
.venv/bin/python -m benchmark --dataset chembl13m --stage prepare
```

## 2. Code and input on the cluster

**Code** comes from the `cluster` branch, which holds only what the benchmark needs
(`backend/benchmark/`, the three ranking modules in `backend/app/services/`, `.gitignore`).
Locally, after committing, refresh and push it:

```bash
bash backend/benchmark/slurm/update_cluster_branch.sh   # from HEAD; pass a ref to use another
git push origin cluster
```

On the cluster, the first time and then on every update:

```bash
git clone -b cluster --single-branch git@github.com:schwedeErik/MoleculeViewer.git chemmaps
cd chemmaps && git pull
```

**Data** is not in git; copy it from `webAPP/` (replace `user@cluster`):

```bash
rsync -avR data/benchmark/cache/chembl13m_input.npz user@cluster:chemmaps/
```

If the MoLFormer embeddings already exist locally (`data/benchmark/cache/<dataset>_molformer.npy`),
add that file too and submit with `EMBED=0` to skip the embedding job.

## 3. On the cluster: environment (once)

```bash
cd chemmaps
module load miniforge3/latest   # Elwetritsch; env.sh does this for the jobs
conda env create -f backend/benchmark/slurm/environment.yml
```

If your cluster loads conda through a module, add that line to
`backend/benchmark/slurm/env.sh`. Check `sinfo` for partition names.

The environment includes PyTorch 2.6 built for CUDA 12.4 (supports the V100). It needs an
NVIDIA driver of version 525 or newer on the GPU nodes; check on a GPU node with:

```bash
srun --gres=gpu:v100:1 --time=00:05:00 nvidia-smi
```

### MoLFormer weights

The embedding job downloads MoLFormer-XL (about 180 MB, Apache-2.0) from the Hugging Face hub,
pinned to one revision. If the GPU nodes have no internet, fetch it once on a login node — the
cache is shared through `$HOME`:

```bash
python -c "from benchmark.embeddings import MODEL, REVISION; from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True); AutoModel.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)"
```

`trust_remote_code=True` runs the model's own code from that pinned revision.

### Which GPU (RPTU Elwetritsch)

Elwetritsch selects the card type through Gres (`--gres=gpu:<type>:<n>`) and routes the job to a
partition itself: it refuses jobs that name the `gpu` partition directly, so leave `PARTITION` and
`GPU_PARTITION` unset there. Types seen with `scontrol show nodes` (December 2026)
include `v100` (14 nodes, 2–16 each), `a100` (2 × 2), `a30` (22 × 2), `a40`, `h100` (1 × 4),
`b200`, `b300`, `l40s` and older RTX/Quadro cards; `a30_2` / `a30_4` are MIG slices of an A30. The jobs ask for:

| Job | GPU | Why |
|---|---|---|
| all GPU jobs | `v100` | the V100s usually start at once, while the four A100s queue; herding chembl13m (1.4M molecules, 4 GB in float32) takes about an hour on a V100, maybe half on an A100, so a wait of more than that cancels the gain |

For a dataset whose float32 embedding matrix exceeds a 16 GB V100 (9M molecules: 28 GB), herding falls
back to half precision; to keep float32 there, use `RANK_GPU=a100` (40 GB+) and accept the queue.

The H100 node (`gpu027`, 4 × H100) would herd faster still, but it belongs to the `bio-csb` group
and is open to others only through the `gpuidle` / `idle` partitions, where a job can presumably be
preempted when the owners need the node. Herding saves nothing until it finishes, so a preempted
job starts over. Check the policy with `scontrol show partition gpuidle | grep -i preempt`; to try it
for the herding job only:

```bash
DATASET=chembl13m RANK_GPU=h100 RANK_PARTITION=gpuidle bash backend/benchmark/slurm/submit.sh
```

To list the GPU types again:

```bash
scontrol show nodes | grep Gres | grep -v null | sort | uniq -c
```

Override per run with `RANK_GPU=<type>` / `EMBED_GPU=<type>`, or `any` for whatever GPU is free.

## 4. Submit

```bash
DATASET=chembl13m PARTITION=<cpu-partition> GPU_PARTITION=<gpu-partition> bash backend/benchmark/slurm/submit.sh
```

This submits chained jobs. The features job runs in parallel with the GPU chain
(embedding, then the embedding orders); scoring waits for both:

```
features (CPU) ─────────────────────────────┐
embed (GPU) -> rank (GPU, embedding orders) ─┴─> scoring array (CPU) -> [ae (GPU)] -> report
```


| Job | Resources | What it does |
|---|---|---|
| `bench-features` | 32 cores, 64 GB, ≤ 2 h | ECFP4, atom pairs, scaffolds, properties (cached) |
| `bench-embed` | 1 GPU, 8 cores, 64 GB, ≤ 4 h | MoLFormer-XL embeddings, one 768-d vector per molecule |
| `bench-rank` (when an `embed_*` ranking is selected) | 1 GPU, 4 cores, 48 GB, ≤ 8 h | whole-dataset kernel herding and typicality on the embeddings; herding 1.4M molecules takes about one to two hours on a V100 |
| `bench-score` array, one task per (ranking, seed) | 8 cores, 48 GB, ≤ 6 h each | computes the order and scores it |
| `bench-ae` (only with `AE=1`) | 1 GPU, 8 cores, 48 GB, ≤ 8 h | autoencoder trained on each top k, scored on reconstructing the whole dataset |
| `bench-report` | 2 cores, 16 GB | merges all parts into the report |

The scoring array runs on CPU nodes, so it never computes an `embed_*` order itself: above
50,000 molecules it stops with an error if the order is not cached (`ALLOW_CPU_RANK=1`
overrides that). If `bench-rank` hits its time limit, resubmit it; orders already cached are
skipped.

Options: `ACCOUNT=<name>`, and `RANKINGS="tanimoto_coverage shuffled"` to
score only some rankings (the report merges them with parts already present),
`EMBED=0` to skip the embedding job (the embeddings must then be uploaded), `FEATURES=0` to skip
the features job (features already cached),
and `AE=1` to add the autoencoder job. It is off by default because its sanity check showed it is too insensitive to separate real rankings (see `benchmark/autoencoder.py`). If `bench-ae` hits its time limit, resubmit only it
(finished parts are skipped) and then the report:

```bash
cd backend && sbatch --export=ALL,DATASET=chembl13m --gres=gpu:a30:1 benchmark/slurm/ae.slurm
```
Watch with `squeue -u $USER`; logs go to `backend/logs/`.

### Example: add the embedding rankings to ZINC 250k

The fingerprint rankings are already scored and the embeddings were computed locally, so upload
the input, the cached features and the embeddings (code: `git pull` on the `cluster` branch), and
run only the GPU orders and two scoring tasks. Do not upload the cached `*_order_embed_*.npy`: the
local ones predate the herding precision fix, so the cluster must compute them anew.

```bash
rsync -avR data/benchmark/cache/zinc250k_input.npz data/benchmark/cache/zinc250k_features.npz data/benchmark/cache/zinc250k_atompair.npz data/benchmark/cache/zinc250k_molformer.npy data/benchmark/zinc250k/parts user@cluster:chemmaps/
# on the cluster, from chemmaps/:
DATASET=zinc250k RANKINGS="embed_herding embed_typicality" EMBED=0 FEATURES=0 bash backend/benchmark/slurm/submit.sh
```

Uploading `parts/` lets the report merge the new rankings with the existing ones.

### Pilot: merged neighbour graph

Stage 1 of the reference-map pilot (`docs/reference_map_proposal_2026-12.md`, section 5): on a
random subsample, UMAP on MoLFormer, on ECFP and on their merged neighbour graph, scored with
checks no map is trained on, ending in a go/no-go line. CPU only; needs the dataset's features and
embeddings, which every map built with `submit_map.sh` has.

```bash
cd backend && DATASET=chembl_mf sbatch benchmark/slurm/pilot.slurm
```

| Job | Resources | What it does |
|---|---|---|
| `pilot-merged-graph` | 16 cores, 64 GB, ≤ 8 h | 200k molecules, 20k scored, 3 repeats of each fit (`N`, `QUERIES`, `REPEATS` to change) |
| `pilot-encoder` | 1 GPU, 16 cores, 64 GB, ≤ 8 h | stages 2 and 3: the same 200k with 20k held out; umap-learn, an encoder and a regress network per graph (`GRAPHS`, `KINDS`) and input (`INPUTS`), `REPEATS` networks each, `STEPS` / `REGRESS_STEPS` training steps |
| `pilot-placement` | array of 6 × (1 GPU, 16 cores, 96 GB, ≤ 8 h) | stage 3b: 2 set-ups × reference sizes 50k / 180k / 1M from a 1.1M subsample; 3 regularisation variants × `REPEATS` encoders each, early-stopped; random and scaffold-split placement against `UMAP.transform` and interpolation |
| `unranked` (`unranked.slurm`) | 32 pieces on any GPU or on 16-core CPU nodes (about 270 molecules/s each), 32–64 GB, ≤ 4 h | MoLFormer embeddings of a large SMILES file for a map without a ranking: one random order instead; `map-settings` takes it from there |
| `map-settings` (`pilot_map_settings.slurm`) | 16 cores, 64 GB (160 GB for 50 neighbours), minutes per step | UMAP settings for clearer clusters on a full map: one neighbour graph, the groups of the whole map (for a map that has none yet), 13 layouts, a report, and the chosen layout as a map of its own; the commands are in the file |
| `near-lists` (`neighbour_lists.slurm`) | 16 cores, 64 GB, 3 min (2.3M molecules) to 11 min (9M) | lists of the 30 most similar molecules, for grouping large views without the vectors (`scripts/build_neighbour_lists.py`); in parts, the commands are in the file |
| `pilot-snap-graph`, then `pilot-snap-mlp` / `pilot-snap-resmlp` | 4 × (16 cores, 96 GB, ≤ 12 h), then 2 × 4 × (1 GPU, 16 cores, 96 GB, ≤ 24 h) | stage 3c: umap-learn graphs for 2 set-ups × 180k / 1M, cached; then each architecture trained for umap-learn's 200 epochs (`EPOCHS`), plain and reg+aug, scored alone, snapped to the most similar molecule within the region it picks, and against server placement |

The reports are `data/benchmark/<slug>/pilot_merged_graph.md` and `pilot_encoder.md` (fetch them
as in section 5); coordinates go to `data/benchmark/cache/<slug>_pilot_merged.npz` and
`<slug>_pilot_encoder.npz`, network weights to `<slug>_<kind>_<graph>_<input>_r<repeat>.pt`.

```bash
cd backend && DATASET=chembl_mf sbatch benchmark/slurm/pilot_encoder.slurm
```

Stage 3b writes one report per array task to `data/benchmark/<slug>/pilot_placement/` and needs a
merge once all six are done (seconds, no GPU; on a login node or locally after fetching the folder):

```bash
cd backend && DATASET=chembl_mf sbatch benchmark/slurm/pilot_placement.slurm
python -m benchmark.pilot_placement --dataset chembl_mf --summarise
```

Stage 3c has two halves. `submit_snap.sh` submits the graph array and both training arrays; each
training task waits only for its own graph (`aftercorr`). Merge when all eight training tasks are done:

```bash
cd backend && DATASET=chembl_mf bash benchmark/slurm/submit_snap.sh
python -m benchmark.pilot_snap --dataset chembl_mf --summarise
```

## 5. Fetch the results

From `webAPP/` locally:

```bash
rsync -av user@cluster:chemmaps/data/benchmark/chembl13m/ data/benchmark/chembl13m/
```

The report is `data/benchmark/chembl13m/report.md`.
