"""Build the explainer's 3D view of embedding space.

In the explainer's opening, aspirin's embedding collapses to one point in a
space of molecules, and a few thousand other PubChem compounds grow out around
it. That space is real: those compounds are a subset of the page's own point
cloud (see build_explainer_data.py), each embedded with MoLFormer-XL
(app.services.molformer) and placed by a 3D UMAP of the embeddings. Aspirin's own embedding, from
molecule.json, is fitted with them, so its point sits where its neighbours are.

Because every point is also a point of the page's cloud, the page can fly each
one from its place in 3D straight to its place on the map.

    python -m scripts.build_explainer_space                 # embed (resumes), project, write
    python -m scripts.build_explainer_space --partial       # project only what is embedded so far

Embedding runs on the CPU at about 8 molecules a second, so the default 12,000
take about 25 minutes; embeddings are cached under data/explainer-cache/ (not
committed) in blocks, with the rank of each molecule, and an interrupted run
picks up where it stopped. The sample builder takes the cached molecules into
its next sample, so a new map with the same molecules needs no new embeddings.

Run build_explainer_data and build_explainer_molecule first.
Writes frontend/public/explainer/<dataset>-space.bin and -space.json:

  bin   uint16 cloud index[count], then int16 x, y, z[count], then int16
        x, y[count] of the 2D layout (all divided by `scale`)
  json  count, scale, aspirin's place in both layouts, the model and the
        UMAP settings

The 2D layout is a second UMAP of the same embeddings, started from the 3D
layout (its two main axes), so neighbourhoods keep their place: on the page
the 3D space visibly flattens into it before the points move on to the app's
own map.
"""

from __future__ import annotations

import argparse
import gzip
import json

import numpy as np

from scripts.build_explainer_data import DATASET, embedded_file, load_tiles, map_dir, public_dir, select

COUNT = 12_000
BLOCK = 1024
SEED = 1
SCALE = 25_000  # int16 units per unit radius; the space is clipped to radius 1.3
FLAT = {"n_components": 2}
UMAP = {"n_components": 3, "n_neighbors": 30, "min_dist": 0.1, "metric": "cosine", "random_state": 0, "compatibility_layout": True}


def smiles_for(slug: str, ranks: np.ndarray) -> list[str]:
    """SMILES by rank, read chunk by chunk from the dataset's SMILES store."""
    store = map_dir(slug) / "smiles"
    index = json.loads((store / "index.json").read_text())
    pos = ranks - index["base"]
    chunk, line = pos // index["chunk_size"], pos % index["chunk_size"]
    out = [""] * len(ranks)
    for c in np.unique(chunk):
        lines = gzip.decompress((store / index["path"].format(chunk=int(c))).read_bytes()).decode().splitlines()
        for i in np.flatnonzero(chunk == c):
            out[i] = lines[line[i]].split("\t")[-1].strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--count", type=int, default=COUNT)
    ap.add_argument("--partial", action="store_true", help="project the embeddings cached so far; embed nothing")
    args = ap.parse_args()

    public = public_dir()
    meta = json.loads((public / f"{args.dataset}-sample.json").read_text())
    molecule = json.loads((public / "molecule.json").read_text())

    # The page's point cloud, exactly as the sample builder picks it.
    xy, rank = load_tiles(args.dataset)
    frame, pick = select(args.dataset, xy, rank, meta["points"])
    assert frame == meta["frame"], "sample out of date: rerun build_explainer_data"
    cloud = rank[pick]

    path = embedded_file(args.dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        known, emb = (np.load(path)[key] for key in ("rank", "emb"))
    else:
        known, emb = np.zeros(0, np.int64), np.zeros((0, 768), np.float32)
    # Molecules on the edge of the map are embedded but not in the sample.
    here = np.isin(known, cloud)
    print(f"{here.sum():,} of {len(known):,} embedded molecules are in the sample", flush=True)

    missing = min(args.count, len(cloud)) - len(known)
    if not args.partial and missing > 0:
        from app.services.molformer import embed  # heavy import: only when embedding

        print("reading SMILES…", flush=True)
        more = np.random.default_rng(SEED).permutation(cloud[~np.isin(cloud, known)])[:missing]
        smiles = smiles_for(args.dataset, more)
        for start in range(0, missing, BLOCK):
            block = embed(smiles[start : start + BLOCK], show_progress=False).astype(np.float32)
            known, emb = np.concatenate([known, more[start : start + BLOCK]]), np.concatenate([emb, block])
            np.savez(path, rank=known, emb=emb)
            print(f"  embedded {len(emb):,}", flush=True)
        here = np.isin(known, cloud)

    emb = emb[here]
    by_rank = np.argsort(cloud)
    subset = by_rank[np.searchsorted(cloud[by_rank], known[here])]
    n = len(emb)
    if n < 500:
        raise SystemExit("fewer than 500 molecules embedded: nothing worth projecting yet")

    import umap  # heavy import

    aspirin = np.asarray(molecule["embedding"]["values"], np.float32)[None]
    print("UMAP to 3D…", flush=True)
    data = np.concatenate([emb, aspirin])
    raw = umap.UMAP(**UMAP).fit_transform(data)

    # The 2D layout starts from the 3D one's two main axes (scaled to the
    # range UMAP's own initialisation uses).
    centred = raw - raw.mean(axis=0)
    axes = np.linalg.svd(centred, full_matrices=False)[2][:2]
    init = centred @ axes.T
    init = 10 * (init - init.min(axis=0)) / (init.max(axis=0) - init.min(axis=0))
    print("UMAP to 2D…", flush=True)
    flat = umap.UMAP(**{**UMAP, **FLAT}, init=init).fit_transform(data)

    def fit(pts: np.ndarray) -> np.ndarray:
        # Centre on the median and scale so most of the cloud fits in the unit
        # ball; the few far stragglers are pulled in to radius 1.3.
        pts = pts - np.median(pts, axis=0)
        pts = pts / np.percentile(np.linalg.norm(pts, axis=1), 97)
        r = np.linalg.norm(pts, axis=1, keepdims=True)
        return pts * np.minimum(1, 1.3 / np.maximum(r, 1e-9))

    pts, flat = fit(raw), fit(flat)
    q = np.rint(pts * SCALE).astype(np.int16)
    q2 = np.rint(flat * SCALE).astype(np.int16)
    out_bin = public / f"{args.dataset}-space.bin"
    out_bin.write_bytes(subset.astype(np.uint16).tobytes() + q[:n].tobytes() + q2[:n].tobytes())
    (public / f"{args.dataset}-space.json").write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "count": int(n),
                "scale": SCALE,
                "aspirin": [round(float(v), 5) for v in pts[n]],
                "aspirin_flat": [round(float(v), 5) for v in flat[n]],
                "model": molecule["embedding"]["model"],
                "umap": UMAP,
                "umap_flat": {**UMAP, **FLAT, "init": "the 3D layout's two main axes"},
            },
            indent=2,
        )
    )
    print(f"{n:,} points -> {out_bin} ({out_bin.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
