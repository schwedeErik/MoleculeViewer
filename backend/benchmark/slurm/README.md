# Running the ranking benchmark on a Slurm cluster

The cluster needs no database: everything the benchmark reads from Postgres is
exported locally into one file, `data/benchmark/cache/<dataset>_input.npz`.

## 1. Locally: export the input file

From `webAPP/backend/`, with the database running:

```bash
.venv/bin/python -m benchmark --dataset chembl13m --stage prepare
```

## 2. Copy code and input to the cluster

From `webAPP/` (replace `user@cluster` and the target folder):

```bash
rsync -avR backend/app/__init__.py backend/app/services/smiles_ranking.py backend/app/services/tanimoto_ranking.py backend/app/services/embedding_ranking.py backend/benchmark data/benchmark/cache/chembl13m_input.npz user@cluster:chemmaps/
```

## 3. On the cluster: environment (once)

```bash
cd chemmaps
conda env create -f backend/benchmark/slurm/environment.yml
```

If your cluster loads conda through a module, add that line to
`backend/benchmark/slurm/env.sh`. Check `sinfo` for partition names.

The environment includes PyTorch 2.6 built for CUDA 12.4 (supports the V100). It needs an
NVIDIA driver of version 525 or newer on the GPU nodes; check on a GPU node with:

```bash
srun --gres=gpu:1 --partition=<gpu-partition> nvidia-smi
```

### MoLFormer weights

The embedding job downloads MoLFormer-XL (about 180 MB, Apache-2.0) from the Hugging Face hub,
pinned to one revision. If the GPU nodes have no internet, fetch it once on a login node — the
cache is shared through `$HOME`:

```bash
python -c "from benchmark.embeddings import MODEL, REVISION; from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True); AutoModel.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)"
```

`trust_remote_code=True` runs the model's own code from that pinned revision.

## 4. Submit

```bash
DATASET=chembl13m PARTITION=<cpu-partition> GPU_PARTITION=<gpu-partition> bash backend/benchmark/slurm/submit.sh
```

This submits four chained jobs, five with `AE=1`. The features and embedding jobs run in
parallel; scoring waits for both:

| Job | Resources | What it does |
|---|---|---|
| `bench-features` | 32 cores, 64 GB, ≤ 2 h | ECFP4, atom pairs, scaffolds, properties (cached) |
| `bench-embed` | 1 GPU, 8 cores, 64 GB, ≤ 4 h | MoLFormer-XL embeddings, one 768-d vector per molecule |
| `bench-score` array, one task per (ranking, seed) | 8 cores, 48 GB, ≤ 6 h each | computes the order and scores it |
| `bench-ae` (only with `AE=1`) | 1 GPU, 8 cores, 48 GB, ≤ 8 h | autoencoder trained on each top k, scored on reconstructing the whole dataset |
| `bench-report` | 2 cores, 16 GB | merges all parts into the report |

Options: `ACCOUNT=<name>`, and `RANKINGS="tanimoto_coverage shuffled"` to
score only some rankings (the report merges them with parts already present),
`EMBED=0` to skip the embedding job (needed by the `embed_*` rankings),
and `AE=1` to add the autoencoder job. It is off by default because its sanity check showed it is too insensitive to separate real rankings (see `benchmark/autoencoder.py`). If `bench-ae` hits its time limit, resubmit only it
(finished parts are skipped) and then the report:

```bash
cd backend && sbatch --export=ALL,DATASET=chembl13m --gres=gpu:1 benchmark/slurm/ae.slurm
```
Watch with `squeue -u $USER`; logs go to `backend/logs/`.

## 5. Fetch the results

From `webAPP/` locally:

```bash
rsync -av user@cluster:chemmaps/data/benchmark/chembl13m/ data/benchmark/chembl13m/
```

The report is `data/benchmark/chembl13m/report.md`.
