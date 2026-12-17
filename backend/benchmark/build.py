"""Build a map dataset from a Hugging Face SMILES set, on the cluster, without a database.

Stages (``python -m benchmark --dataset <slug> --stage <stage>``), in order:

``download``  (CPU)  download SMILES from the hub, canonicalise them with RDKit, drop unparseable
                     ones and duplicates, compute MACCS keys. Writes ``<slug>_input.npz`` — the same
                     input file the benchmark uses, minus map coordinates and live ranks.
``embed``     (GPU)  MoLFormer-XL embeddings (``embeddings.py``).
``rank``      (GPU)  whole-dataset kernel herding on the embeddings: the map's rank, 1 = most
                     representative (``app/services/embedding_ranking.py``).
``umap``      (CPU)  2D map coordinates: L2-normalised embeddings (cosine geometry) → PCA →
                     UMAP. Writes ``<slug>_umap.npy``.
``export``    (CPU)  everything the app needs, under ``data/maps/<slug>/``:

    csv/<slug>.csv        smiles, rank, lng, lat, embedding (pgvector literal ``[v1,…]``)
    app/ranked/           compact Deepscatter tiles in rank order (``ctile-v1``)
    app/shuffled/         the same points in random order (baseline)
    app/smiles/           SMILES store: gzip chunks by rank (``scripts/compact_deepscatter_tiles.py``)
    app/embeddings/       embedding store: float16 chunks by rank (``EMBED_STORE`` below)
    app/dataset.json      catalog entry for the app
    <slug>-app.tar.zst    app/ as one compressed file, for the download (``pack``)

Then the usual benchmark stages (``features``, ``score``, ``report``) score the rankings on it.
``app/`` is what gets downloaded and imported locally (``scripts/import_map.py``); the CSV stays
on the cluster unless you fetch it explicitly.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import data

# Dimensions UMAP sees: 0 = all 768 (the default). PCA 64 kept only 74% of ChEMBL's variance. Inputs
# too large for the GPU (PubChem 31 GB; ChEMBL 7 GB on a 16 GB card) run cuML batched, with the data
# in host memory and clusters sized to the GPU; see project(). UMAP_PCA=<k> reduces to k dimensions first.
UMAP_PCA = int(os.environ.get("UMAP_PCA", "0"))
UMAP_KW = {"n_neighbors": 15, "min_dist": 0.1}  # the thesis settings
TILE_SIZE = 50_000
SMILES_CHUNK = 2048
EMBED_CHUNK = 2048  # molecules per embedding chunk: 2048 × 768 × 2 bytes = 3 MB


def maps_dir(slug: str) -> Path:
    return data.data_root() / "maps" / slug


def umap_path(slug: str) -> Path:
    return data.cache_dir() / f"{slug}_umap.npy"


# --------------------------------------------------------------------------- download


def _prep_chunk(smiles: list[str]):
    """Canonical SMILES (None if RDKit cannot parse it) and MACCS bits, for one chunk."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys

    RDLogger.DisableLog("rdApp.*")
    canon: list[str | None] = []
    maccs = np.zeros((len(smiles), 167), dtype=np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s.strip()) if isinstance(s, str) and s.strip() else None
        if mol is None:
            canon.append(None)
            continue
        canon.append(Chem.MolToSmiles(mol))  # also drops explicit hydrogens
        maccs[i] = np.frombuffer(MACCSkeys.GenMACCSKeys(mol).ToBitString().encode(), dtype=np.uint8) - 48
    return canon, maccs


def download(slug: str, repo_id: str, column: str = "smiles", splits: list[str] | None = None, limit: int = 0) -> Path:
    from datasets import load_dataset

    splits = splits or ["train"]
    t0 = time.time()
    raw: list[str] = []
    for split in splits:
        part = load_dataset(repo_id, split=split)[column]
        print(f"  {repo_id} [{split}]: {len(part):,} rows", flush=True)
        raw.extend(part)
        if limit and len(raw) >= limit:
            break
    if limit:
        raw = raw[:limit]
    print(f"  downloaded {len(raw):,} SMILES in {time.time() - t0:.0f}s; canonicalising on {data._workers()} cores…", flush=True)

    chunks = [raw[i : i + 5000] for i in range(0, len(raw), 5000)]
    with Pool(data._workers()) as pool:
        parts = pool.map(_prep_chunk, chunks)
    canon = [c for p in parts for c in p[0]]
    maccs = np.concatenate([p[1] for p in parts])

    keep, seen = [], set()
    invalid = duplicate = 0
    for i, c in enumerate(canon):
        if c is None:
            invalid += 1
        elif c in seen:
            duplicate += 1
        else:
            seen.add(c)
            keep.append(i)
    keep = np.asarray(keep, dtype=np.int64)
    smiles = np.asarray([canon[i] for i in keep], dtype=object)
    path = data.input_path(slug)
    data._save_npz(path, ids=np.arange(len(keep), dtype=np.int64), smiles=smiles, maccs=maccs[keep])
    source = {
        "repo_id": repo_id, "column": column, "splits": splits, "limit": limit,
        "rows": len(raw), "invalid": invalid, "duplicates": duplicate, "kept": len(keep),
    }
    (data.cache_dir() / f"{slug}_source.json").write_text(json.dumps(source, indent=2))
    print(f"  kept {len(keep):,} ({invalid:,} unparseable, {duplicate:,} duplicates) -> {path} ({time.time() - t0:.0f}s)", flush=True)
    return path


# --------------------------------------------------------------------------- umap


def _free_gpu_gb() -> float:
    """Free memory on the current GPU in GB (cuML's environment has CuPy)."""
    try:
        import cupy

        return cupy.cuda.runtime.memGetInfo()[0] / 1e9
    except Exception:  # noqa: BLE001 - no CuPy/GPU: assume a 16 GB card
        return 15.0


def project(slug: str, *, pca: int = UMAP_PCA, sample: int = 500_000, seed: int = 0) -> np.ndarray:
    """Cosine geometry → PCA → UMAP; cached. Uses cuML on a GPU when it is installed."""
    from sklearn.decomposition import PCA

    from .embeddings import embedding_path

    from .embeddings import nonfinite_rows

    E = np.load(embedding_path(slug), mmap_mode="r")
    n = len(E)
    t0 = time.time()
    bad = nonfinite_rows(E)
    if len(bad):
        raise SystemExit(f"{len(bad):,} embedding rows are NaN/inf (first {bad[0]}); rerun --stage embed to repair them")

    def normed(a: int, b: int) -> np.ndarray:
        x = np.asarray(E[a:b], dtype=np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    if pca:
        rng = np.random.default_rng(seed)
        fit_idx = np.sort(rng.choice(n, size=min(sample, n), replace=False))
        model = PCA(n_components=pca, svd_solver="randomized", random_state=seed)
        model.fit(np.asarray(E[fit_idx], dtype=np.float32) / np.linalg.norm(E[fit_idx], axis=1, keepdims=True))
        X = np.empty((n, pca), dtype=np.float32)
        for a in range(0, n, 500_000):
            X[a : a + 500_000] = model.transform(normed(a, min(a + 500_000, n)))
        kept = float(model.explained_variance_ratio_.sum())
        print(f"  PCA 768 -> {pca} on {len(fit_idx):,} molecules keeps {kept:.1%} of the variance ({time.time() - t0:.0f}s)", flush=True)
    else:
        X = np.empty((n, E.shape[1]), dtype=np.float32)  # filled in chunks: no second full-size copy
        for a in range(0, n, 500_000):
            X[a : a + 500_000] = normed(a, min(a + 500_000, n))

    fit_kw: dict = {}
    try:
        from cuml.manifold import UMAP  # noqa: F401

        backend = "cuML (GPU)"
        kw: dict = dict(n_components=2, metric="euclidean", **UMAP_KW)
        # Too large for the GPU at once (PubChem: 31 GB): keep X in host memory and build the kNN graph
        # with NN-descent in k clusters (cuML 24.10: build_kwds nnd_n_clusters plus
        # fit_transform(..., data_on_host=True)). Every point lands in 2 clusters, and neighbours are
        # only found within them, so fewer, larger clusters are more accurate. A cluster's data
        # (2 × X / k) may take 40% of the free GPU memory; the rest is NN-descent's graphs and
        # workspace. UMAP_BATCHED=1/0 forces batching on or off, UMAP_NND_CLUSTERS sets k.
        gb = X.nbytes / 1e9
        budget = 0.4 * _free_gpu_gb()
        batched = os.environ.get("UMAP_BATCHED", "1" if gb > budget else "0") == "1"
        if batched:
            k = int(os.environ.get("UMAP_NND_CLUSTERS") or max(2, int(np.ceil(2 * gb / budget))))
            kw.update(build_algo="nn_descent", build_kwds={"nnd_n_clusters": k})
            fit_kw["data_on_host"] = True
            backend = f"cuML (GPU), kNN graph in {k} batches, data in host memory ({gb:.1f} GB)"
        reducer = UMAP(**kw)
    except ImportError:
        if os.environ.get("REQUIRE_GPU_UMAP") == "1":
            raise SystemExit("cuML is not importable in this environment, but the job asked for GPU UMAP")
        from umap import UMAP

        backend = "umap-learn (CPU)"
        reducer = UMAP(n_components=2, metric="euclidean", n_jobs=data._workers(), low_memory=True, **UMAP_KW)
    print(f"  UMAP on {n:,} × {X.shape[1]} with {backend}…", flush=True)
    xy = np.asarray(reducer.fit_transform(X, **fit_kw), dtype=np.float32)
    path = umap_path(slug)
    tmp = path.with_name(f".{path.stem}.tmp.npy")
    np.save(tmp, xy)
    tmp.replace(path)
    print(f"  UMAP done in {time.time() - t0:.0f}s -> {path}", flush=True)
    return xy


# --------------------------------------------------------------------------- export


def _rank_from_order(order: np.ndarray) -> np.ndarray:
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(1, len(order) + 1)
    return rank


def _vector_literal(row: np.ndarray) -> str:
    return "[" + ",".join(f"{v:.5g}" for v in row) + "]"


def write_csv(path: Path, smiles, rank, xy, E, *, with_embedding: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_rank = np.argsort(rank)
    t0 = time.time()
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["smiles", "rank", "lng", "lat"] + (["embedding"] if with_embedding else []))
        for a in range(0, len(by_rank), 100_000):
            idx = by_rank[a : a + 100_000]
            emb = np.asarray(E[np.sort(idx)], dtype=np.float32) if with_embedding else None
            pos = {j: p for p, j in enumerate(np.sort(idx))} if with_embedding else None
            for i in idx:
                row = [smiles[i], int(rank[i]), float(xy[i, 0]), float(xy[i, 1])]
                if with_embedding:
                    row.append(_vector_literal(emb[pos[i]]))
                w.writerow(row)
            if a and a % 1_000_000 == 0:
                print(f"    csv {a:,}/{len(by_rank):,} ({time.time() - t0:.0f}s)", flush=True)
    print(f"  wrote {path} ({path.stat().st_size / 1e9:.1f} GB, {time.time() - t0:.0f}s)", flush=True)


def write_embedding_store(out: Path, E, by_rank: np.ndarray, chunk: int = EMBED_CHUNK) -> None:
    """Rank-ordered float16 chunks, laid out like the SMILES store.

    The molecule with rank ``k`` is row ``(k - 1) % chunk_size`` of chunk ``(k - 1) // chunk_size``
    (file ``<chunk>.f16``: ``rows × dim`` little-endian float16, row-major).
    """
    out.mkdir(parents=True, exist_ok=True)
    n, dim = len(by_rank), E.shape[1]
    n_chunks = (n + chunk - 1) // chunk
    for c in range(n_chunks):
        idx = by_rank[c * chunk : (c + 1) * chunk]
        order = np.argsort(idx)
        block = np.empty((len(idx), dim), dtype="<f2")
        block[order] = np.asarray(E[idx[order]], dtype=np.float32).astype("<f2")  # sorted reads from the mmap
        block.tofile(out / f"{c}.f16")
    (out / "index.json").write_text(json.dumps({
        "key": "rank", "base": 1, "count": n, "chunk_size": chunk, "chunks": n_chunks,
        "path": "{chunk}.f16", "dim": dim, "dtype": "float16", "model": "MoLFormer-XL",
    }, indent=2) + "\n")
    print(f"  embedding store: {n:,} × {dim} float16 in {n_chunks} chunks ({n * dim * 2 / 1e9:.2f} GB)", flush=True)


def _raw_tiles(tmp: Path, slug: str, order: str, xy, smiles, rank, *, seed: int = 42) -> None:
    """One quadfeather tile tree (with SMILES, which compaction moves to the store)."""
    from scripts import build_deepscatter_tiles as tiles

    n = len(rank)
    rows = np.argsort(rank) if order == "ranked" else np.random.default_rng(seed).permutation(n)
    work = tmp / f"csv_{order}"  # quadfeather leaves scratch files next to its input
    work.mkdir()
    src = work / f"{order}.csv"
    with src.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "id", "rank", "smiles"])
        for i in rows:
            w.writerow([float(xy[i, 0]), float(xy[i, 1]), int(i) + 1, int(rank[i]), smiles[i]])
    dest = tmp / "raw" / order
    tiles.run_quadfeather(src, dest, TILE_SIZE)
    tiles.inject_deepscatter_metadata(dest)
    tiles.cast_ids_to_float64(dest)
    shutil.rmtree(work)
    (dest / "manifest.json").write_text(json.dumps({
        "slug": slug, "order": order, "seed": seed if order == "shuffled" else None,
        "tile_size": TILE_SIZE, "include_smiles": False, "count": n, "max_rank": n,
        "bounds": {"min_x": float(xy[:, 0].min()), "max_x": float(xy[:, 0].max()),
                   "min_y": float(xy[:, 1].min()), "max_y": float(xy[:, 1].max())},
        "source_url_path": f"/deepscatter/{slug}/{order}",
        "embedding_store": "../embeddings/index.json",
        "notes": "MoLFormer map: rank = embedding kernel herding; shuffled = same points in random order.",
    }, indent=2) + "\n")


def export(slug: str, *, name: str | None = None, csv_embedding: bool = True) -> Path:
    from scripts import compact_deepscatter_tiles as compact

    from .embeddings import embedding_path

    inp = np.load(data.input_path(slug), allow_pickle=True)
    smiles = inp["smiles"]
    n = len(smiles)
    order = np.load(data.cache_dir() / f"{slug}_order_embed_herding.npy")
    xy = np.load(umap_path(slug))
    E = np.load(embedding_path(slug), mmap_mode="r")
    if not (len(order) == len(xy) == len(E) == n):
        raise SystemExit(f"size mismatch: {n:,} SMILES, order {len(order):,}, umap {len(xy):,}, embeddings {len(E):,}")
    rank = _rank_from_order(order)
    out = maps_dir(slug)
    app = out / "app"
    if app.exists():
        shutil.rmtree(app)
    t0 = time.time()

    write_csv(out / "csv" / f"{slug}.csv", smiles, rank, xy, E, with_embedding=csv_embedding)

    with tempfile.TemporaryDirectory(prefix=f"map_{slug}_", dir=out) as tmp:
        tmp = Path(tmp)
        for o in ("ranked", "shuffled"):
            print(f"  tiles: {o}…", flush=True)
            _raw_tiles(tmp, slug, o, xy, smiles, rank)
        rc = compact.main([str(tmp / "raw"), str(app), "--chunk-size", str(SMILES_CHUNK)])
        if rc:
            raise SystemExit(f"compaction failed ({rc})")

    write_embedding_store(app / "embeddings", E, order)
    source = data.cache_dir() / f"{slug}_source.json"
    entry = {
        "slug": slug,
        "name": name or slug,
        "embedding_method": "molformer",
        "embedding_dim": int(E.shape[1]),
        "molecule_count": n,
        "deepscatter_only": True,
        "precomputed_lods": [],
        "deepscatter_orders": ["ranked", "shuffled"],
        "ranking": "embedding kernel herding (MoLFormer-XL, cosine)",
        "source": json.loads(source.read_text()) if source.is_file() else None,
    }
    (app / "dataset.json").write_text(json.dumps(entry, indent=2) + "\n")
    size = sum(p.stat().st_size for p in app.rglob("*") if p.is_file())
    print(f"  app files: {app} ({size / 1e9:.2f} GB) in {time.time() - t0:.0f}s", flush=True)
    pack(slug)
    return out


def archive_path(slug: str) -> Path:
    return maps_dir(slug) / f"{slug}-app.tar.zst"


def pack(slug: str) -> Path:
    """app/ as one zstd-compressed tar next to it, for a single-file download (fetch_map.sh)."""
    import tarfile

    import pyarrow as pa

    app = maps_dir(slug) / "app"
    if not (app / "dataset.json").is_file():
        raise SystemExit(f"no exported app files in {app}")
    dest = archive_path(slug)
    part = dest.with_name(dest.name + ".part")
    t0 = time.time()
    with pa.CompressedOutputStream(str(part), "zstd") as stream, tarfile.open(fileobj=stream, mode="w|") as tar:
        tar.add(app, arcname="app")
    part.replace(dest)
    size = sum(p.stat().st_size for p in app.rglob("*") if p.is_file())
    print(f"  archive: {dest} ({dest.stat().st_size / 1e9:.2f} GB of {size / 1e9:.2f} GB) in {time.time() - t0:.0f}s", flush=True)
    return dest


if __name__ == "__main__":
    # Light entry point for the UMAP job: needs only NumPy, scikit-learn and cuML (or umap-learn),
    # so it runs in the separate RAPIDS environment (environment-umap.yml) without torch or RDKit.
    import argparse

    ap = argparse.ArgumentParser(prog="python -m benchmark.build")
    ap.add_argument("stage", choices=["umap", "pack"])
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    t = time.time()
    (project if a.stage == "umap" else pack)(a.dataset)
    print(f"done in {time.time() - t:.0f}s", flush=True)
