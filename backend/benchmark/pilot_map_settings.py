"""Which UMAP settings give clear clusters on a full map, and do they keep the true neighbours?

The maps use UMAP's defaults (15 neighbours, min_dist 0.1). On 250,000 molecules of ZINC and of
ChEMBL two changes helped: ``min_dist`` 0, and weaker links between molecules of different
overview groups (``scripts/build_overview_groups.py``). This runs them on a whole map, all from
one neighbour graph:

* ``current``          the maps' settings, but with umap-learn on the CPU instead of cuML
* ``tight``            min_dist 0
* ``mild``             links between groups at 30 % of their strength
* ``mild_tight``       both
* ``push_tight``       min_dist 0 and 15 instead of 5 random molecules pushed away per link
* ``mild_push_tight``  all three
* ``near50_...``       50 instead of 15 neighbours per molecule (its own graph: ``knn --neighbours 50``)
* ``..._pca``          the same, but starting from the first two PCA axes instead of the spectral layout

Weakening the links draws gaps that the data only partly has: with 4 % instead of 30 %, UMAP drew
equally clean islands from random numbers without any clusters. ``in own group`` in the report
shows it: the closer it is to the share among the true neighbours, the more honest the gaps.

Stages, run from ``backend/`` (Slurm: ``benchmark/slurm/pilot_map_settings.slurm``)::

    python -m benchmark.pilot_map_settings knn    --dataset chembl_mf --groups groups.u8.gz   # or without, then:
    python -m benchmark.pilot_map_settings groups --dataset pubchem9m_mf --code groups.cjs
    python -m benchmark.pilot_map_settings fit    --dataset chembl_mf --variant mild_tight
    python -m benchmark.pilot_map_settings report --dataset chembl_mf
    python -m benchmark.pilot_map_settings map    --dataset chembl_mf --variant mild_tight --slug chembl_mf_groups --name "..."

``knn`` needs ``--stage embed`` and the order of the molecules: herding (``--stage rank``), or random
for a map without a ranking (``benchmark/unranked.py``). ``groups`` finds the groups of a map that
has none yet; ``--code`` is the viewer's grouping code, written where the frontend is installed:
``python -c "from pathlib import Path; from scripts.build_overview_groups import bundle; bundle(Path('groups.cjs'))"``.
``report`` writes
``data/benchmark/<slug>/pilot_map_settings.md`` and the positions of a sample for drawing; ``map``
writes ``data/maps/<new slug>/app`` with tiles, SMILES and vector files.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import data
from .embeddings import embedding_path

K = 15
QUERIES, PAIRS, SAMPLE = 3000, 100_000, 250_000
MILD = 0.3
VARIANTS: dict[str, tuple[float | None, dict]] = {
    "current": (None, {}),
    "tight": (None, dict(min_dist=0.0)),
    "mild": (MILD, {}),
    "mild_tight": (MILD, dict(min_dist=0.0)),
    "mild_tight_pca": (MILD, dict(min_dist=0.0, init="pca")),
    "push_tight": (None, dict(min_dist=0.0, negative_sample_rate=15)),
    "mild_push_tight": (MILD, dict(min_dist=0.0, negative_sample_rate=15)),
    "current_pca": (None, dict(init="pca")),
    "tight_pca": (None, dict(min_dist=0.0, init="pca")),
    "push_tight_pca": (None, dict(min_dist=0.0, negative_sample_rate=15, init="pca")),
    "mild_push_tight_pca": (MILD, dict(min_dist=0.0, negative_sample_rate=15, init="pca")),
    "near50_tight_pca": (None, dict(n_neighbors=50, min_dist=0.0, init="pca")),
    "near50_mild_tight_pca": (MILD, dict(n_neighbors=50, min_dist=0.0, init="pca")),
}
START = time.time()


def say(text: str) -> None:
    print(f"{text} ({time.time() - START:.0f}s)", flush=True)


def folder(slug: str) -> Path:
    path = data.cache_dir() / f"{slug}_map_settings"
    path.mkdir(parents=True, exist_ok=True)
    return path


def molecule_order(slug: str) -> tuple[np.ndarray, bool]:
    """Molecule at rank 1, 2, ...; and whether that is a ranking or only a random order."""
    random = data.cache_dir() / f"{slug}_order_random.npy"
    if random.exists():
        return np.load(random), False
    return np.load(data.cache_dir() / f"{slug}_order_embed_herding.npy"), True


def unit_vectors(slug: str, step: int = 200_000) -> np.ndarray:
    raw = np.load(embedding_path(slug), mmap_mode="r")
    out = np.empty(raw.shape, np.float32)
    for a in range(0, len(raw), step):
        x = np.asarray(raw[a : a + step], np.float32)
        out[a : a + step] = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    if not np.isfinite(out).all():
        raise SystemExit("the embeddings hold NaN or inf; rerun --stage embed to repair them")
    return out


def knn(slug: str, groups: Path | None, cpus: int) -> None:
    from pynndescent import NNDescent
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    vec = unit_vectors(slug)
    n, out = len(vec), folder(slug)
    say(f"{n:,} x {vec.shape[1]}")

    order, _ = molecule_order(slug)
    if len(order) != n:
        raise SystemExit(f"{n:,} embeddings, {len(order):,} ranks")
    if groups:
        by_rank = np.frombuffer(gzip.decompress(groups.read_bytes()), np.uint8)
        if len(by_rank) != n:
            raise SystemExit(f"{n:,} embeddings, {len(by_rank):,} groups")
        group = np.empty(n, np.uint8)
        group[order] = by_rank
        np.save(out / "group.npy", group)

    # One more than UMAP uses (it counts the molecule itself): the groups need K others. Finished lists
    # are used again: the search holds on to so much memory that the check below may not fit after it
    # (9M molecules went over 220 GB). Delete index.npy to search anew.
    if (out / "index.npy").exists() and (out / "dist.npy").exists() and np.load(out / "index.npy", mmap_mode="r").shape == (n, K + 1):
        index = np.load(out / "index.npy")
        say("neighbour lists from an earlier run")
    else:
        index, dist = NNDescent(vec, n_neighbors=K + 1, metric="euclidean", n_jobs=cpus, random_state=1).neighbor_graph
        np.save(out / "index.npy", index)
        np.save(out / "dist.npy", np.ascontiguousarray(dist))
        del dist
        gc.collect()
    near = index[:, 1:]
    pieces, label = connected_components(
        coo_matrix((np.ones(near.size, np.uint8), (np.repeat(np.arange(n), near.shape[1]), near.ravel())), shape=(n, n)),
        directed=False,
    )
    say(f"neighbours; {pieces:,} separate pieces, the largest with {np.bincount(label).max() / n:.2%} of the molecules")

    rng = np.random.default_rng(0)
    query = rng.choice(n, min(QUERIES, n), replace=False)
    best = []
    for a in range(0, len(query), 100):  # exact: unit vectors, so the largest dot product is the nearest
        q = query[a : a + 100]
        dot = vec[q] @ vec.T
        dot[np.arange(len(q)), q] = -np.inf
        best.append(np.argpartition(-dot, K, axis=1)[:, :K])
    best = np.concatenate(best)
    a, b = rng.integers(0, n, (2, PAIRS))
    np.savez(out / "truth.npz", query=query, best=best, a=a, b=b, far=np.linalg.norm(vec[a] - vec[b], axis=1))
    found = np.mean([len(set(x) & set(y)) for x, y in zip(best, index[query])]) / K
    say(f"{found:.1%} of the true neighbours are in the graph")


def find_groups(slug: str, code: Path, most: int = 40, dims: int = 128, memory_mb: int = 100_000) -> None:
    """Overview groups from the neighbour graph, as build_overview_groups.py makes them for a finished map."""
    from scripts.build_overview_groups import run_groups, write_groups

    vec, out = unit_vectors(slug), folder(slug)
    n, (order, _) = len(vec), molecule_order(slug)
    # Only the typical molecule of each group comes from the vectors, so fewer numbers do; Node reads at most 2 GB.
    sample = vec[np.sort(np.random.default_rng(0).choice(n, min(200_000, n), replace=False))]
    mean = sample.mean(0)
    axes = np.linalg.eigh(np.cov((sample - mean).T))[1][:, ::-1][:, :dims].astype(np.float32)
    step = np.abs((sample - mean) @ axes).max() / 127
    small = np.empty((n, dims), np.int8)
    for a in range(0, n, 200_000):
        small[a : a + 200_000] = np.clip(np.round((vec[a : a + 200_000] - mean) @ axes / step), -127, 127)
    del vec
    index = np.load(out / "index.npy")
    if index.shape[1] <= K:
        raise SystemExit("an older neighbour graph without the extra neighbour; run knn again")
    other = index != np.arange(n)[:, None]
    other[other.all(axis=1), -1] = False  # same vector as others: a molecule may miss in its own list
    near = index[other].reshape(n, -1)[:, :K]
    rank = np.empty(n, np.int64)  # from 0
    rank[order] = np.arange(n)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        rank[near[order]].astype("<i4").tofile(f"{tmp}/near")  # everything by rank, like the files of the app
        small[order].tofile(f"{tmp}/vec")
        del small, near, index, other
        say(f"{n:,} molecules written for Node")
        of, found = run_groups(Path(tmp), code, dims, most, memory_mb)
    dest = out / "groups"
    dest.mkdir(exist_ok=True)
    write_groups(dest, 1, of, found)
    group = np.empty(n, np.uint8)
    group[order] = np.frombuffer(of, np.uint8)
    np.save(out / "group.npy", group)
    say(f"{len(found['sizes'])} groups of {min(found['sizes']):,} to {max(found['sizes']):,}")


def graph_only(slug: str, neighbours: int, cpus: int) -> None:
    """The neighbour graph again with more neighbours; the true neighbours to check against stay the same."""
    from pynndescent import NNDescent

    vec, out = unit_vectors(slug), folder(slug)
    say(f"{len(vec):,} x {vec.shape[1]}")
    index, dist = NNDescent(vec, n_neighbors=neighbours, metric="euclidean", n_jobs=cpus, random_state=1).neighbor_graph
    np.save(out / f"index_{neighbours}.npy", index)
    np.save(out / f"dist_{neighbours}.npy", np.ascontiguousarray(dist))
    say(f"{neighbours} neighbours each")


def fit(slug: str, variant: str, cpus: int) -> None:
    import umap
    import umap.umap_ as inner

    weight, extra = VARIANTS[variant]
    out = folder(slug)
    vec, group = unit_vectors(slug), None
    many = f"_{extra['n_neighbors']}" if "n_neighbors" in extra else ""
    k = extra.get("n_neighbors", K)
    graph = (*(np.ascontiguousarray(np.load(out / f"{part}{many}.npy")[:, :k]) for part in ("index", "dist")), None)
    if weight is not None:
        # UMAP multiplies links between different labels by exp(-far_dist), at most 8 % with its own option.
        original = inner.discrete_metric_simplicial_set_intersection
        inner.discrete_metric_simplicial_set_intersection = lambda s, y, far_dist=None, **kw: original(s, y, far_dist=-math.log(weight))
        group = np.load(out / "group.npy").astype(int)
    settings = {**dict(n_neighbors=K, min_dist=0.1, metric="euclidean", n_jobs=cpus, verbose=True, precomputed_knn=graph), **extra}
    say(f"{variant}: start")
    xy = umap.UMAP(**settings).fit_transform(vec, group)
    if not np.isfinite(xy).all():
        raise SystemExit("UMAP returned NaN or inf")
    np.save(out / f"xy_{variant}.npy", xy.astype(np.float32))
    say(f"{variant}: done")


def specks(xy: np.ndarray, cells: int = 400) -> tuple[int, float]:
    """Number of small separate clumps on the map, and the share of the molecules in them."""
    from scipy import ndimage

    lo, hi = np.quantile(xy, 0.002, axis=0), np.quantile(xy, 0.998, axis=0)
    cell = np.floor((xy - lo) / ((hi - lo).max() / cells)).astype(int)
    cell = cell[((cell >= 0) & (cell < cells)).all(axis=1)]
    count = np.zeros((cells, cells))
    np.add.at(count, tuple(cell.T), 1)
    label, _ = ndimage.label(count > 0, np.ones((3, 3)))
    size = np.bincount(label.ravel(), count.ravel())[1:]
    small = size[size < 0.001 * len(xy)]
    return len(small), float(small.sum() / len(xy))


def report(slug: str) -> None:
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr

    out = folder(slug)
    truth, group = np.load(out / "truth.npz"), np.load(out / "group.npy")
    query, best, a, b, far = (truth[k] for k in ("query", "best", "a", "b", "far"))
    n = len(group)
    maps = {"map in the app": data.cache_dir() / f"{slug}_umap.npy"}
    maps |= {v: out / f"xy_{v}.npy" for v in VARIANTS}
    sample = np.sort(np.random.default_rng(1).choice(n, min(SAMPLE, n), replace=False))
    drawn = {"group": group[sample]}
    lines = [
        f"# UMAP settings on the full map: {slug}, {n:,} molecules",
        "",
        f"{len(query):,} molecules asked. True neighbours in the own group: {(group[best] == group[query][:, None]).mean():.1%}.",
        "",
        "| map | true among 15 nearest | in own group | far distances (Spearman) | small clumps | molecules in them |",
        "|---|---|---|---|---|---|",
    ]
    for name, path in maps.items():
        if not path.exists():
            continue
        xy = np.load(path).astype(np.float64)
        drawn[name.replace(" ", "_")] = xy[sample].astype(np.float32)
        near = cKDTree(xy).query(xy[query], K + 1, workers=-1)[1]
        near = np.array([[j for j in row if j != i][:K] for row, i in zip(near, query)])
        hit = np.array([len(set(x) & set(y)) for x, y in zip(near, best)]) / K
        clumps, share = specks(xy)
        lines.append(
            f"| {name} | {hit.mean():.1%} ± {hit.std() / len(hit) ** 0.5:.1%} | {(group[near] == group[query][:, None]).mean():.1%} "
            f"| {spearmanr(np.linalg.norm(xy[a] - xy[b], axis=1), far)[0]:.2f} | {clumps:,} | {share:.1%} |"
        )
        say(lines[-1])
    dest = data.data_root() / "benchmark" / slug
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "pilot_map_settings.md").write_text("\n".join(lines) + "\n")
    np.savez_compressed(out / "drawn.npz", **drawn)


def write_map(slug: str, variant: str, new: str, name: str, rows: int | None) -> None:
    from scripts import build_vector_tiles, compact_deepscatter_tiles

    from . import build

    if new == slug:
        raise SystemExit("--slug must differ from the dataset: the map in the app stays as it is")
    smiles = np.load(data.input_path(slug), allow_pickle=True)["smiles"]
    order, ranked = molecule_order(slug)
    xy = np.load(folder(slug) / f"xy_{variant}.npy")
    if not (len(smiles) == len(order) == len(xy)):
        raise SystemExit("SMILES, ranks and positions differ in length")
    out = build.maps_dir(new)
    app = out / "app"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for o in ("ranked", "shuffled") if ranked else ("ranked",):
            build._raw_tiles(Path(tmp), new, o, xy, smiles, build._rank_from_order(order))
            say(f"tiles: {o}")
        if not ranked:  # the only order is random; rank is just the key of the SMILES and vector files
            (Path(tmp) / "raw/ranked").rename(Path(tmp) / "raw/shuffled")
        if compact_deepscatter_tiles.main([str(Path(tmp) / "raw"), str(app), "--chunk-size", str(build.SMILES_CHUNK)]):
            raise SystemExit("compaction failed")
    # The vector files need the embeddings; the app does not, so they are not part of the new map.
    rows = min(rows or len(xy), len(xy))
    # Read whole: the ranks jump all over the file, which is slow on the cluster's disks.
    build.write_embedding_store(app / "embeddings", np.load(embedding_path(slug)), order[:rows])
    say("vectors by rank")
    if build_vector_tiles.main([str(app), "--rows", str(rows)] if rows < len(xy) else [str(app)]):
        raise SystemExit("vector files failed")
    shutil.rmtree(app / "embeddings")
    groups = folder(slug) / "groups"  # by rank, which is the same in every map of these molecules
    if groups.exists():
        shutil.copytree(groups, app / "groups", dirs_exist_ok=True)
        if VARIANTS[variant][0] is not None:  # the viewer then says that the layout pulls them apart
            index = json.loads((groups / "index.json").read_text()) | {"apart": True}
            (app / "groups/index.json").write_text(json.dumps(index, separators=(",", ":")))
    for path in app.glob("*/manifest.json"):
        manifest = json.loads(path.read_text())
        manifest.pop("embedding_store", None)
        manifest["notes"] = f"Positions: UMAP variant '{variant}' of benchmark/pilot_map_settings.py; {'ranks' if ranked else 'molecules'} as in {slug}."
        if groups.exists():
            manifest["group_store"] = "../groups/index.json"
        if not ranked:
            manifest |= {"order": "shuffled", "seed": None, "ranking": None, "source_url_path": f"/deepscatter/{new}/shuffled"}
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    (app / "dataset.json").write_text(json.dumps({
        "slug": new, "name": name, "embedding_method": "molformer", "embedding_dim": 768, "molecule_count": len(xy),
        "deepscatter_only": True, "precomputed_lods": [], "deepscatter_orders": ["ranked", "shuffled"] if ranked else ["shuffled"],
        "ranking": "embedding kernel herding (MoLFormer-XL, cosine)" if ranked else None, "umap": variant, "same_molecules_as": slug,
    }, indent=2) + "\n")
    say(f"map: {app}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["knn", "groups", "fit", "report", "map"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--groups", type=Path, help="knn: groups.u8.gz of the map (one byte per molecule, by rank)")
    ap.add_argument("--code", type=Path, help="groups: the viewer's grouping code as one file (see above)")
    ap.add_argument("--rows", type=int, help="map: vector files for the first molecules only")
    ap.add_argument("--neighbours", type=int, default=K, help="knn: another number only adds a second graph")
    ap.add_argument("--variant", choices=VARIANTS, help="fit, map: the settings")
    ap.add_argument("--slug", help="map: folder of the new map")
    ap.add_argument("--name", help="map: its name in the app")
    ap.add_argument("--cpus", type=int, default=data._workers())
    args = ap.parse_args()
    needs = {"knn": [], "groups": ["code"], "fit": ["variant"], "report": [], "map": ["variant", "slug", "name"]}[args.stage]
    if missing := [f"--{a}" for a in needs if getattr(args, a) is None]:
        ap.error(f"{args.stage} needs {', '.join(missing)}")
    if args.stage == "knn" and args.neighbours != K:
        graph_only(args.dataset, args.neighbours, args.cpus)
    elif args.stage == "knn":
        knn(args.dataset, args.groups, args.cpus)
    elif args.stage == "groups":
        find_groups(args.dataset, args.code)
    elif args.stage == "fit":
        fit(args.dataset, args.variant, args.cpus)
    elif args.stage == "report":
        report(args.dataset)
    else:
        write_map(args.dataset, args.variant, args.slug, args.name, args.rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
