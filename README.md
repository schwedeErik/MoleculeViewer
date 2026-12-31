# ChemMaps

**Interactive, zoomable maps of large chemical libraries in the browser.**

ChemMaps is the software for the Master's thesis *"ChemMaps: Real-Time Interactive Exploration of Large-Scale Chemical Spaces"* (RPTU Kaiserslautern-Landau, 2026). It works in two stages:

- **Offline pipeline.** Turns a list of SMILES strings into a map:
  1. computes a fingerprint for each molecule (MACCS or Morgan),
  2. gives every molecule a unique importance rank using farthest-point sampling,
  3. projects the molecules to 2D with UMAP,
  4. writes the result as a tile tree.
- **Web explorer.** Renders the map with [Deepscatter](https://github.com/nomic-ai/deepscatter):
  - Coarse zoom levels show the best-ranked molecules.
  - Zooming in or raising the level-of-detail (LOD) slider adds more.
  - Clicking a molecule shows its structure.

## Try it now: https://chemmaps.de

The static demo at **[chemmaps.de](https://chemmaps.de)** runs entirely in the browser. You don't need to install anything.

- **Datasets:** PubChem (9 M molecules), ChEMBL (2.3 M) and ZINC 250k, all from MoLFormer embeddings.
- **Similar groups:** colour the molecules in view by similarity, group again within a group, and move similar ones together. See [Similar groups](#similar-groups-prototype).
- **Random order:** the molecules load in one random order, so every view shows a random sample. The importance order of the thesis did not show more than that, so it is left out here; maps built locally can still have it.
- **Controls:** pan and zoom, the LOD slider (point budget), point size, and hover/click for structure details. Structures are drawn client-side from SMILES.
- **Not included:** the demo has no backend, so you can't upload datasets and the legacy deck.gl/MVT viewer isn't available. For those, run the full stack locally (below).

The demo runs the frontend of `develop` in static mode, with the maps on Cloudflare Pages. See [Static build](#static-build-chemmapsde).

---

## Repository layout

```
backend/
  app/                FastAPI service (datasets, tiles, molecule details, uploads)
    services/         pipeline code: featurization, ranking, UMAP, export, tiling
  scripts/            command-line tools: dataset build, tile build, evaluation
frontend/             React + Vite + TypeScript explorer (Deepscatter, legacy deck.gl view)
db/
  init/               schema applied automatically on first `docker compose up`
  migrations/         upgrades for databases created by older versions
data/                 generated data (tiles, CSVs, caches are gitignored)
  eval_rq1*/, eval_rq2/   evaluation results used in the thesis (tables, figures)
docs/                 ranking algorithm notes and slides
docker-compose.yml    PostgreSQL + PostGIS + pgvector
```

## Requirements

- Docker (for the database)
- Python 3.12
- Node.js 20+
- Optional: an NVIDIA GPU with RAPIDS cuML. UMAP falls back to CPU `umap-learn`, which is slow for more than a few hundred thousand molecules.

---

## Run locally (full stack)

### 1. Start the database

```bash
docker compose up -d db
export DATABASE_URL="postgresql://app:app@localhost:5432/molecules"
```

On first start, `db/init/` creates the `datasets`, `molecule_map`, and `molecule_details` tables. The credentials `app:app` are for local development only.

### 2. Start the backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Health check: <http://localhost:8000/health>. The backend reads `DATABASE_URL`; the default is the value above.

### 3. Start the frontend

```bash
cd frontend
npm install --legacy-peer-deps
npm run dev
```

Open <http://localhost:5173>. Vite forwards `/api/*` to the backend on port 8000.

The map is empty until a dataset exists. To add one, either upload a pipeline CSV in the UI, or build one as described in the next section.

---

## Build a dataset

### Step 1: Run the pipeline (SMILES → ranked 2D map)

The pipeline downloads SMILES from Hugging Face, computes fingerprints, ranks, and projects. It writes a CSV and a matching SQL loader script.

```bash
cd backend && source .venv/bin/activate
python -m scripts.build_map_dataset \
  --repo-id edmanft/zinc250k --column smiles --limit 250000 \
  --method maccs --metric euclidean \
  --out-dir ./out --name zinc250k --dataset-slug zinc250k --dataset-name "ZINC 250k"
```

The options above (`--method maccs --metric euclidean`) and the defaults of `--n-neighbors 15` and `--min-dist 0.1` are the settings used in the thesis.

How ranking works:

- **Up to 50,000 molecules:** exact farthest-point sampling.
- **Larger libraries:** a hierarchical approximation. Details are in [`docs/ranking_algorithm_presentation.md`](docs/ranking_algorithm_presentation.md) and `backend/app/services/smiles_ranking.py`.

For large libraries, run the pipeline on a GPU machine:

- **Google Colab:** use [`backend/scripts/build_map_dataset_colab.ipynb`](backend/scripts/build_map_dataset_colab.ipynb) on a GPU runtime. Afterwards, download `out/*.csv` and `out/*_load.sql`.
- **Slurm cluster:**
  1. Set up the environment once with `bash scripts/setup_conda_env.sh`, then `conda activate molmap-build`.
  2. Edit `scripts/build_map_dataset.slurm`.
  3. Submit it with variables, for example `REPO_ID=edmanft/zinc250k LIMIT=250000 sbatch scripts/build_map_dataset.slurm`.

### Step 2: Load into PostgreSQL

```bash
psql "$DATABASE_URL" -f backend/out/zinc250k_load.sql
psql "$DATABASE_URL" -c "SELECT d.slug, COUNT(*) FROM molecule_map m JOIN datasets d ON d.id = m.dataset_id GROUP BY d.slug;"
```

The loader script contains the absolute path of the CSV. If you move the CSV, edit the `\copy` line.

### Step 3: Build the Deepscatter tiles

```bash
cd backend
python -m scripts.build_deepscatter_tiles --dataset zinc250k                    # ranked (importance order)
python -m scripts.build_deepscatter_tiles --dataset zinc250k --order shuffled   # random baseline (RQ1 ablation)
```

- **Output:** tiles are written to `data/deepscatter/<slug>/{ranked,shuffled}/` and served at `/deepscatter/<slug>/<order>/…`.
- **From a CSV:** add `--csv <file> --slug <slug>` to build directly from a pipeline CSV, without loading it into the database first.
- **SMILES in tiles:** `--include-smiles` stores SMILES in the tiles so that details work without the database. The tiles become about 2–3× larger.

### Alternative: upload in the UI

In the dataset dialog, upload a pipeline CSV (`smiles,rank,lng,lat,…`). The backend builds the tiles in a background job.

### Embedding dimension

`molecule_details.embedding` is `vector(167)` (MACCS). To store Morgan fingerprints (2048 bits), change the dimension in `db/init/010_schema.sql` before the database is created.

---

## Legacy deck.gl / MVT viewer (RQ2 baseline)

The explorer toolbar also has the earlier deck.gl viewer. It reads Mapbox Vector Tiles with a rank threshold per zoom level, in one of two modes:

- **Live mode** queries PostGIS for every tile and works as soon as a dataset is in the database.
- **Precomputed mode** reads PMTiles archives, which you build with:

```bash
cd backend
python -m scripts.build_precomputed_tiles --dataset zinc250k --max-zoom 10
```

This writes `data/tile_cache/<slug>/lod_1.pmtiles … lod_6.pmtiles`.

---

## Reproduce the thesis evaluation

All scripts run from `backend/` with `DATABASE_URL` set. Results go to `data/eval_*/` as CSV tables, figures, and a Markdown summary.

```bash
# RQ1: ranked vs shuffled prefixes (fill distance, cluster coverage, scaffolds, redundancy)
python -m scripts.eval_rq1 --datasets zinc10k zinc250k chembl13m

# RQ1, large libraries: 10 shuffle seeds, cluster round-robin baseline,
# and the exact-vs-hierarchical FPS "bridge" on 25,000-molecule subsamples
python -m scripts.eval_rq1_large --datasets zinc250k chembl13m --shuffle-seeds 10 --bridge-n 25000

# RQ2: asset sizes and cold-load transfer (needs the backend running on :8000)
python -m scripts.eval_rq2 --api-base http://127.0.0.1:8000 --repeats 3
```

Two things to know before rerunning these:

- **RQ2 tiles fetched:** the thesis's RQ2 numbers came from a version of `eval_rq2.py` that downloaded the *complete* Deepscatter tree. The thesis documents this. The current script fetches only tiles up to quadtree depth 2 (`OVERVIEW_MAX_DEPTH`).
- **Tile size:** the RQ2 asset sizes in the thesis refer to tiles built *without* `--include-smiles`. Build without it if you want comparable numbers.

---

## Static build (chemmaps.de)

The frontend also runs **without a backend** when it is built with `VITE_STATIC=true`. In static mode:

- **Datasets:** the catalog comes from `frontend/src/staticDatasets.json`.
- **Tiles:** loaded from `frontend/public/deepscatter/<slug>/<order>/`.
- **Structures:** drawn in the browser from the SMILES stored in the tiles, using `smiles-drawer`. In the full stack they come from the backend (RDKit).
- **Hidden features:** upload, delete, and the legacy MVT viewer.

To run static mode locally:

```bash
# 1. Build tiles that contain SMILES (needed for structure drawings without a backend)
cd backend
python -m scripts.build_deepscatter_tiles --dataset zinc250k --include-smiles
python -m scripts.build_deepscatter_tiles --dataset zinc250k --order shuffled --include-smiles

# 2. Copy them into the frontend (gitignored on main) and list the dataset in src/staticDatasets.json
mkdir -p ../frontend/public/deepscatter
cp -r ../data/deepscatter/zinc250k ../frontend/public/deepscatter/

# 3. Run or build
cd ../frontend
npm run dev:static      # local preview without a backend
npm run build:pages     # production build into frontend/dist
```

**Deployment.** Pushing to the [`static-gh-pages`](https://github.com/schwedeErik/MoleculeViewer/tree/static-gh-pages) branch publishes the page to GitHub Pages under `chemmaps.de` ([workflow](.github/workflows/github-pages.yml)). To ship changes, merge `develop` into it.

The maps are not part of the page, as GitHub Pages allows 1 GB and they have 3.2 GB. They are on Cloudflare Pages, whose free plan has no limit for the total but one of 20,000 files per project, so there are four projects:

| Project | Content | Files | Size |
|---|---|---|---|
| `chemmaps-maps` | everything except the three below | 7,217 | 356 MB |
| `chemmaps-pubchem-vectors` | vectors of PubChem 9M (MoLFormer) | 19,942 | 1,514 MB |
| `chemmaps-pubchem-lists` | its lists of similar molecules | 17,581 | 715 MB |
| `chemmaps-chembl-details` | vectors and lists of ChEMBL (MoLFormer, clear groups) | 9,692 | 569 MB |

The build finds them through `VITE_DATA_URL` and lists the maps of `frontend/src/hostedDatasets.json`. To upload new files:

```bash
cd backend
python -m scripts.prepare_hosting ../data/hosted   # one folder per project; prints the upload commands
npx wrangler login                                 # once, in the browser
```

---

## Similar groups (prototype)

A 2D map cannot keep all similar molecules together. This view marks which molecules on screen really belong together, using their embedding vectors or, on the maps built from MACCS, their fingerprints.

**The groups** are listed on the left, all of them, largest first, each with its colour, a typical structure and its number of molecules (the line at the bottom of a card compares it with the largest group). Pointing at a card or at a dot makes the group stand out, together with the groups most similar to it (fainter); clicking selects it, and several can be selected. Below the list are the three groups most similar to the last one selected. Which groups are similar comes from the vectors, not from the map, where groups side by side may be unrelated.

**The bar at the bottom** has the actions:

- *Group this view* finds the groups among the dots the map draws in the view, or a sample of them.
- *Group selected* finds finer groups among the molecules of the selected groups only, wherever they are on the map. When there are more than allowed, it takes a part of them; else it takes all, except that on large maps up to a tenth that lie far from the others can be left out, as finding them would mean loading the whole map. The list says how many it took.
- The slider *At most 2,000 dots* sets how many are grouped at once, up to 250,000. *Exact* thins the map (or fills it up) until exactly this number is in the view, at every zoom, so that all of them are used; moving *Detail* ends that.
- *Arrange* moves similar dots together. While it is on, every further step is arranged as well; switching it off puts the dots back.

Every result can be the start of a **further step**, as often as there are molecules for it: zoom in and press *Group this view*, or select groups and press *Group selected*. A step starts from where the dots are at that moment. When the map has more molecules of the same kind, a step is filled up with them: a molecule is added when most of the five dots it is most similar to belong to the part that the step is about. This is an estimate, and some of them belong elsewhere. The steps are listed above the groups, and a click on one goes back to it with its selection and arrangement; Escape goes back one step, *Map* leaves the groups.

**Arranging** runs live, round by round, until you press *Stop* (or 400 rounds are done); *Continue* adds more rounds. A small curve shows how many of the most similar molecules sit side by side: when it is flat, more rounds hardly help. The slider from *Before* to *After* replays the movement group by group. *Traces* (off at first) draws a line from each dot's place before to where it is now, for the group you point at or select, and with up to 5,000 dots also for each group while it moves. *Balance* sets what matters more, with one handle in a triangle, and the dots follow while you drag: similar molecules side by side, similar groups near each other (using the mid-near pairs of PaCMAP), or dots that stay in place. The goals compete; next to each one stands how well it is met. In the middle, about as many similar molecules are side by side as this layout can reach, so moving towards that corner mostly gives the dots more freedom.

**Speed.** On a laptop with Intel graphics, 20,000 dots take about 2 seconds, 50,000 about 4 to 5, 100,000 about 11 and 250,000 about 30 (with 1.3 GB of memory), plus the download; maps with prepared lists of similar molecules (see below) show the groups much sooner. While all this runs, the map itself is drawn less often unless it moves ([frontend/src/drawLess.ts](frontend/src/drawLess.ts)), as drawing a million dots in every frame made comparing three times as slow. Above 4,000 the most similar molecules are searched for with a shortcut that finds about 95% of them. It runs on the graphics card ([frontend/src/untangle/gpuNeighbours.ts](frontend/src/untangle/gpuNeighbours.ts)) or, without a usable one, on several processor cores with NN-descent ([frontend/src/untangle/neighbours.ts](frontend/src/untangle/neighbours.ts)), which takes about as long for vectors and 1.5 times as long for fingerprints. The groups are the ones that keep the most links between similar molecules inside, compared with chance (modularity). They are formed on the graphics card too ([frontend/src/untangle/gpuGroups.ts](frontend/src/untangle/gpuGroups.ts)), with many molecules changing group at once, after the parallel correlation clustering of [Shi et al. (2021)](https://arxiv.org/abs/2108.01731); for small views or without a usable graphics card, by Leiden on the processor ([frontend/src/untangle/groups.ts](frontend/src/untangle/groups.ts)), which reaches the same quality but takes about ten times as long. The layout of *Arrange* runs on the graphics card through WebGL 2, with all dots moving at once ([frontend/src/untangle/gpuArranger.ts](frontend/src/untangle/gpuArranger.ts)): about 30 rounds per second up to 50,000 dots and 15 to 20 with 100,000 on a laptop with Intel graphics. Without a usable graphics card it runs on the processor ([frontend/src/untangle/layout.ts](frontend/src/untangle/layout.ts)), slower and with somewhat fewer similar molecules side by side. Everything runs in the browser.

It appears for maps that have small vector files next to their tiles:

```bash
cd backend
python -m scripts.build_vector_tiles ../data/maps/chembl_mf/app                  # from embeddings/
python -m scripts.build_vector_tiles ../frontend/public/deepscatter/zinc250k     # without them: MACCS from smiles/
cd ../frontend && npm run dev:static                              # lists the maps in data/maps as well
```

Embeddings are reduced to 256 numbers with PCA (`--dims`), one byte each, which gave practically the same groups as all 768; with 64 the groups changed. The 2.3 million molecules of ChEMBL (MoLFormer) take about a minute and 815 MB for both load orders. Fingerprints take about a minute for ZINC 250k and ten for ChEMBL. PubChem's 9 million take about 5 core hours, so either cover only its first million (about 10 minutes):

```bash
python -m scripts.build_vector_tiles ../frontend/public/deepscatter/pubchem9m --rows 1000000
```

or all of them on the cluster ([backend/benchmark/slurm/README.md](backend/benchmark/slurm/README.md)). The first million is enough for views down to about 5% of the map's width, because the map draws the highest-ranked molecules first and by default at most 2,000 are grouped. Closer in, only about one dot in ten has a fingerprint, and the panel says so.

For large views the vectors are a long download. Lists of the 30 most similar molecules of each molecule, prepared for several densities of dots, are about a fifth of that and need no search:

```bash
python -m scripts.build_neighbour_lists ../data/maps/zinc250k_mf/app      # after build_vector_tiles
```

With them, the groups are formed from the lists and shown first. The vectors follow in the background, and with them the typical structures, the most similar groups and *Arrange*. For 50,000 dots of ZINC 250k (MoLFormer) and a fresh browser, the groups appear after 2.5 to 3 seconds instead of 9 to 11 at 50 Mbit/s, and after 4 instead of 17 at 10 Mbit/s. They are slightly worse, because some similar molecules are off screen or missing: modularity 0.005 to 0.02 lower than from a full search. Close-ups with few dots, where that would cost more, and views of up to 4,000 dots still use only the vectors ([frontend/src/untangle/neighbourStore.ts](frontend/src/untangle/neighbourStore.ts)). The lists take 2.5 minutes and 37 MB for both load orders of ZINC 250k.

Maps with millions of molecules are done on the cluster ([backend/benchmark/slurm/neighbour_lists.slurm](backend/benchmark/slurm/neighbour_lists.slurm)). The lists hold at least 97% of the truly most similar molecules (checked for 200 random ones at each density):

| Map | Molecules | Lists | Time on the cluster | Groups of 50,000 dots with / without lists |
|---|---|---|---|---|
| ChEMBL (MoLFormer, clear groups) | 2,332,202 | 322 MB for two load orders | 3 minutes | 1 to 1.5 / 6.5 s |
| PubChem 9M (MoLFormer) | 8,999,908 | 714 MB | 11 minutes | 1 to 2 / 5.5 s |

The seconds are for a laptop with Intel graphics and the files on the same computer; over the internet the difference is larger, as the lists for such a view are 3 MB and the vectors 20 MB. On these maps, too, the modularity is 0.003 to 0.022 lower than from a full search. ChEMBL (MoLFormer) without clear groups has no lists yet.

These maps could also group a million dots, in 15 to 25 seconds and with 2 GB of memory. The slider ends at 250,000 for now (`MOST_OFFERED` in [frontend/src/untangle/useUntangle.ts](frontend/src/untangle/useUntangle.ts)), because so many cannot be arranged. The groups would come from the lists alone (41 to 46 MB), the typical structures and the most similar groups from a sample of 50,000 dots (20 MB). On PubChem, 84% of the 15 molecules truly most similar to one are then in its group, against 79% with 250,000 dots and 6 to 7% by chance (checked for 2,000 random ones). The few molecules whose similar ones are all out of view join the group of the closest dot on the map, which is an estimate.

The view a map opens with is not grouped in the browser. It can be coloured by groups of the whole map, worked out once beforehand with the same method:

```bash
python -m scripts.build_overview_groups ../data/maps/chembl_mf/app
```

This takes half a minute for ZINC 250k, 4.5 minutes for ChEMBL and 7 minutes (4.6 GB of memory) for the 2.3 million molecules of ChEMBL (MoLFormer), and writes one small file (0.2 to 1.6 MB) with 40 groups, plus a few tiny ones that are linked to no other. The map then opens coloured by them, with their typical structures in the legend, where *Colour by* switches back to the rank. Zoomed in, *Group this view* works out finer groups for the dots on screen, as described above; a group keeps its colour where most of its molecules had it on the map. Maps without the file open coloured by rank.

---

## Database migrations

`db/init/` applies only to a **fresh** database volume. A database created by an older version may still have the single `molecules` table. To upgrade one, run the migrations in `db/migrations/` once, in order:

```bash
psql "$DATABASE_URL" -f db/migrations/030_multidataset.sql
psql "$DATABASE_URL" -f db/migrations/040_map_details.sql
```

To start over instead, run `docker compose down -v` (this deletes all loaded data).

---

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/datasets` | List datasets with their available tile variants |
| POST | `/datasets` | Upload a pipeline CSV and start an import job |
| GET | `/datasets/jobs/{job_id}` | Import job progress |
| DELETE | `/datasets/{slug}` | Delete a dataset and its tiles |
| GET | `/deepscatter/{slug}/{order}/{path}` | Static quadfeather tile files (`ranked` / `shuffled`) |
| GET | `/molecules/{id}?dataset=` | Molecule details (SMILES, rank, coordinates) |
| GET | `/molecules/{id}/structure.svg?dataset=` | RDKit structure depiction |
| GET | `/bounds?dataset=` | Bounding box, count, and rank range |
| GET | `/tiles/{z}/{x}/{y}.mvt?dataset=&rank_max=` | Legacy live vector tile |
| GET | `/datasets/{slug}/pmtiles/{lod}.pmtiles` | Legacy precomputed vector-tile archive |
| GET | `/datasets/{slug}/tiles-manifest` | Metadata of the precomputed archives |

## How the level of detail works

- **Row order is the importance order.** Molecules are sorted by rank and written to a quadfeather tile tree, so each row's index in the files equals its rank − 1.
- **Deepscatter draws a rank prefix.** It draws every point inside the viewport whose index is at most `max_points · zoom^1.6`, where `zoom_balance` = 0.2.
- **What that means on screen:** the full view shows exactly the `max_points` best-ranked molecules, and zooming in reveals further ranks.
- **Effect of the shuffled tree:** a tree built in shuffled order shows a uniformly random subset of the same size instead.

## Licenses and notes

- Deepscatter is licensed CC BY-NC-SA 4.0.
- The default credentials and the permissive CORS setting are for local development only.
