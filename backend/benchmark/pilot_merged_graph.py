"""Pilot stage 1: does a map drawn from merged MoLFormer + ECFP neighbours keep more chemistry?

The go/no-go test of ``docs/reference_map_proposal_2026-12.md`` (section 5, stage 1). On a random
subsample it fits UMAP with the maps' settings (15 neighbours, min_dist 0.1) four ways:

* ``molformer``     L2-normalised MoLFormer embeddings (cosine geometry), like the current maps
* ``ecfp``          ECFP4 bits with the Jaccard (Tanimoto) metric
* ``union``         both neighbour graphs merged as a fuzzy union (umap-learn's ``+``)
* ``intersection``  umap-learn's soft intersection (``*``): edges in only one graph are down-weighted

and scores every map on a fixed set of query molecules. The decision rests on two checks no map is
trained on:

* ``prop_r2@k``  R² of predicting the 9 RDKit properties (standardised) as the mean over the k
                 nearest map neighbours, averaged over properties (k = 15 and 100)
* ``scaffold``   share of the 15 nearest map neighbours with the query's Bemis-Murcko scaffold
                 (queries without rings are left out: they all share the empty scaffold)

For context, three more that each favour one source:

* ``ecfp_rec``, ``mf_rec``  share of the 15 nearest Tanimoto / cosine neighbours that are also among
                 the 15 nearest on the map
* ``density``    Spearman correlation of local crowding on the map (distance to the 15th
                 neighbour) with crowding in Tanimoto space

UMAP runs in parallel and is then not deterministic, so each fit is repeated (the combined layouts
get a seed per repeat, see ``composition_seed``). Go means the union map
beats the better single-source map on both property R²@15 and scaffold share by more than twice the
spread between repeats.

Run from ``backend/`` (needs ``--stage features`` and ``--stage embed``; the current map's
coordinates are scored too when they exist):

    python -m benchmark.pilot_merged_graph --dataset chembl_mf
    python -m benchmark.pilot_merged_graph --dataset zinc250k --n 3000 --queries 1000 --repeats 2

Writes ``data/benchmark/<slug>/pilot_merged_graph.md`` and ``.json``, and every fit's coordinates to
``data/benchmark/cache/<slug>_pilot_merged.npz``.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import time
import warnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from . import data, embeddings

K = 15
K_PROP = (15, 100)
K_MAX = max(K, *K_PROP)
SINGLE = ("molformer", "ecfp")
FITS = (*SINGLE, "union", "intersection")
DECIDE_ON = ("prop_r2@15", "scaffold")
METRICS = ("prop_r2@15", "prop_r2@100", "scaffold", "ecfp_rec", "mf_rec", "density")


def load_subsample(slug: str, n: int, seed: int):
    """Random subsample: ECFP bits, normalised MoLFormer vectors, properties, scaffolds, map xy."""
    inp = np.load(data.input_path(slug), allow_pickle=False)  # ids and xy only; SMILES stay unread
    ids = inp["ids"]
    total = len(ids)
    feats = np.load(data.cache_dir() / f"{slug}_features.npz")
    if not np.array_equal(feats["ids"], ids):
        raise RuntimeError(f"{slug}_features.npz does not match the dataset; rerun --stage features")
    emb = embeddings.load(slug)
    if len(emb) != total:
        raise RuntimeError(f"embeddings have {len(emb)} rows, dataset has {total}")

    sub = np.sort(np.random.default_rng(seed).choice(total, min(n, total), replace=False))
    mf = np.asarray(emb[sub], dtype=np.float32)
    ok = np.isfinite(mf).all(axis=1) & (np.linalg.norm(mf, axis=1) > 0)
    if not ok.all():
        print(f"  dropping {int((~ok).sum())} molecules with unusable embeddings", flush=True)
    sub, mf = sub[ok], mf[ok]
    mf /= np.linalg.norm(mf, axis=1, keepdims=True)
    ecfp = np.unpackbits(feats["ecfp_packed"][sub], axis=1).astype(bool)
    props = feats["props"][sub].astype(np.float64)
    scaffold = feats["scaffold_id"][sub]
    try:
        xy_map = np.asarray(data._coordinates(slug, inp), dtype=np.float64)[sub]
    except FileNotFoundError:
        xy_map = None
    return sub, total, ecfp, mf, props, scaffold, xy_map


def knn_highd(sim, queries: np.ndarray, k: int, chunk: int):
    """k most similar molecules (self excluded) for each query, by brute force in query chunks."""
    idx = np.empty((len(queries), k), np.int64)
    val = np.empty((len(queries), k), np.float32)
    for a in range(0, len(queries), chunk):
        rows = queries[a : a + chunk]
        S = sim(rows)
        S[np.arange(len(rows)), rows] = -np.inf
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        s = np.take_along_axis(S, part, axis=1)
        order = np.argsort(-s, axis=1, kind="stable")
        idx[a : a + len(rows)] = np.take_along_axis(part, order, axis=1)
        val[a : a + len(rows)] = np.take_along_axis(s, order, axis=1)
    return idx, val


def knn_2d(xy: np.ndarray, queries: np.ndarray, k: int):
    """k nearest map neighbours (self excluded) of each query, with distances."""
    d, i = cKDTree(xy).query(xy[queries], k=k + 1, workers=-1)
    keep = i != queries[:, None]
    keep[keep.all(axis=1), -1] = False  # self not among the k + 1 (exact duplicates): drop the last
    return i[keep].reshape(len(queries), k), d[keep].reshape(len(queries), k)


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    return float((a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1).mean() / a.shape[1])


class Scorer:
    def __init__(self, queries, ecfp, mf, props, scaffold, chunk):
        self.q = queries
        t0 = time.time()
        bits = ecfp.astype(np.float32)
        count = bits.sum(axis=1)

        def tanimoto(rows):
            inter = bits[rows] @ bits.T
            return inter / np.maximum(count[rows, None] + count[None, :] - inter, 1)

        self.ecfp_nb, ecfp_sim = knn_highd(tanimoto, queries, K_MAX, chunk)
        self.mf_nb, mf_sim = knn_highd(lambda rows: mf[rows] @ mf.T, queries, K_MAX, chunk)
        self.ecfp_r15 = 1.0 - ecfp_sim[:, K - 1]
        self.mf_r15 = 1.0 - mf_sim[:, K - 1]
        del bits
        print(f"  exact Tanimoto and cosine neighbours of {len(queries):,} queries in {time.time() - t0:.0f}s", flush=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.z = (props - np.nanmean(props, axis=0)) / np.nanstd(props, axis=0)
        self.prop_ok = np.isfinite(self.z[queries]).all(axis=1)
        self.scaffold = scaffold
        rings = props[queries, data.PROPERTY_NAMES.index("rings")]
        self.scaf_ok = (scaffold[queries] >= 0) & (rings > 0)
        same = np.bincount(scaffold[scaffold >= 0])
        n_same = np.where(scaffold[queries] >= 0, same[scaffold[queries].clip(0)] - 1, 0)
        self.scaffold_ceiling = float(np.mean(np.minimum(n_same[self.scaf_ok], K) / K))

    def __call__(self, nb: np.ndarray, r15: np.ndarray) -> dict[str, float]:
        out = {}
        zq = self.z[self.q]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for k in K_PROP:
                pred = np.nanmean(self.z[nb[:, :k]], axis=1)
                ok = self.prop_ok & np.isfinite(pred).all(axis=1)
                res = ((pred[ok] - zq[ok]) ** 2).sum(axis=0)
                tot = ((zq[ok] - zq[ok].mean(axis=0)) ** 2).sum(axis=0)
                out[f"prop_r2@{k}"] = float(np.mean(1.0 - res / tot))
        same = self.scaffold[nb[:, :K]] == self.scaffold[self.q][:, None]
        out["scaffold"] = float(same[self.scaf_ok].mean())
        out["ecfp_rec"] = overlap(nb[:, :K], self.ecfp_nb[:, :K])
        out["mf_rec"] = overlap(nb[:, :K], self.mf_nb[:, :K])
        out["density"] = float(
            spearmanr(np.log(np.maximum(self.ecfp_r15, 1e-6)), np.log(np.maximum(r15, 1e-9))).statistic
        )
        return out

    def score_map(self, xy: np.ndarray) -> dict[str, float]:
        nb, d = knn_2d(np.asarray(xy, dtype=np.float64), self.q, K_MAX)
        return self(nb, d[:, K - 1])


def fit_umap(X: np.ndarray, metric: str, cpus: int):
    import umap

    return umap.UMAP(n_neighbors=15, min_dist=0.1, metric=metric, n_jobs=cpus, low_memory=True).fit(X)


@contextlib.contextmanager
def composition_seed(seed: int):
    """umap-learn lays out a combined model (``a + b``, ``a * b``) with a fixed ``check_random_state(42)``,
    so repeats would only vary the input graphs, not the layout. Swap in a per-repeat seed meanwhile."""
    import umap.umap_ as umap_module

    original = umap_module.check_random_state
    umap_module.check_random_state = lambda _seed: np.random.RandomState(seed)
    try:
        yield
    finally:
        umap_module.check_random_state = original


def _mean_sd(values: list[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def decide(results: dict[str, dict[str, list[float]]], repeats: int):
    go, lines = True, []
    for m in DECIDE_ON:
        best = max(SINGLE, key=lambda s: _mean_sd(results[s][m])[0])
        u_mean, u_sd = _mean_sd(results["union"][m])
        b_mean, b_sd = _mean_sd(results[best][m])
        gap, spread = u_mean - b_mean, max(u_sd, b_sd)
        ok = gap > 2 * spread if repeats > 1 else gap > 0
        go &= ok
        lines.append(
            f"- `{m}`: union {u_mean:.3f} vs best single source ({best}) {b_mean:.3f}: "
            f"gap {gap:+.3f}, repeat spread (sd) {spread:.3f} -> {'pass' if ok else 'fail'}"
        )
    if repeats == 1:
        lines.append("- one repeat only: no spread estimate, the decision is indicative")
    return go, lines


def report_md(slug, meta, refs, context, results, go, lines) -> str:
    head = "| map | " + " | ".join(METRICS) + " |\n|---|" + "---|" * len(METRICS) + "\n"
    rows = []
    for name, vals in refs.items():
        rows.append(f"| {name} | " + " | ".join(f"{vals[m]:.3f}" for m in METRICS) + " |")
    for name, vals in context.items():
        rows.append(f"| {name} | " + " | ".join(f"{vals[m]:.3f}" for m in METRICS) + " |")
    for name in FITS:
        cells = []
        for m in METRICS:
            mean, sd = _mean_sd(results[name][m])
            cells.append(f"{mean:.3f} ± {sd:.3f}" if meta["repeats"] > 1 else f"{mean:.3f}")
        rows.append(f"| UMAP: {name} | " + " | ".join(cells) + " |")
    return (
        f"# Pilot stage 1: merged neighbour graph ({slug})\n\n"
        f"{meta['n']:,} of {meta['total']:,} molecules, {meta['queries']:,} queries, "
        f"{meta['repeats']} repeat(s), umap-learn {meta['umap']}, {meta['minutes']:.0f} min. "
        f"Scaffold ceiling (share of the 15 neighbours that could share the scaffold): "
        f"{meta['scaffold_ceiling']:.3f}.\n\n"
        "Decision metrics: `prop_r2@15`, `scaffold` (no map is trained on them). Context only: "
        "`ecfp_rec` favours ECFP, `mf_rec` favours MoLFormer, `density` follows Tanimoto crowding. "
        "High-dimensional rows are ceilings, not maps.\n\n"
        + head
        + "\n".join(rows)
        + f"\n\n## Decision: {'GO' if go else 'NO-GO'}\n\n"
        + "\n".join(lines)
        + "\n"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=200_000, help="subsample size (default 200k)")
    ap.add_argument("--queries", type=int, default=20_000, help="molecules scored per map (default 20k)")
    ap.add_argument("--repeats", type=int, default=3, help="UMAP fits per graph (default 3)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the subsample and query choice")
    ap.add_argument("--cpus", type=int, default=data._workers())
    ap.add_argument("--chunk", type=int, default=500, help="queries per block in the exact neighbour search")
    args = ap.parse_args(argv)

    import umap

    t_start = time.time()
    slug = args.dataset
    sub, total, ecfp, mf, props, scaffold, xy_map = load_subsample(slug, args.n, args.seed)
    n = len(sub)
    rng = np.random.default_rng(args.seed + 1)
    queries = np.sort(rng.choice(n, min(args.queries, n), replace=False))
    print(f"== {slug}: {n:,} of {total:,} molecules, {len(queries):,} queries, {args.repeats} repeat(s), {args.cpus} cores", flush=True)

    scorer = Scorer(queries, ecfp, mf, props, scaffold, args.chunk)
    refs = {
        "ECFP4 Tanimoto, 2048-D (ceiling)": scorer(scorer.ecfp_nb, scorer.ecfp_r15),
        "MoLFormer cosine, 768-D (ceiling)": scorer(scorer.mf_nb, scorer.mf_r15),
    }
    context = {}
    if xy_map is not None:
        context[f"current map (fit on all {total:,})"] = scorer.score_map(xy_map)
    for name, vals in {**refs, **context}.items():
        print(f"  {name:44s} " + "  ".join(f"{m} {vals[m]:.3f}" for m in METRICS), flush=True)

    results = {name: {m: [] for m in METRICS} for name in FITS}
    coords = {"subsample": sub, "queries": queries}
    timings: dict[str, list[float]] = {name: [] for name in FITS}
    coords_path = data.cache_dir() / f"{slug}_pilot_merged.npz"
    for r in range(args.repeats):
        models = {}
        for name, X, metric in (("molformer", mf, "euclidean"), ("ecfp", ecfp, "jaccard")):
            t0 = time.time()
            models[name] = fit_umap(X, metric, args.cpus)
            timings[name].append(time.time() - t0)
        for name, combine in (("union", lambda a, b: a + b), ("intersection", lambda a, b: a * b)):
            t0 = time.time()
            with composition_seed(1000 + r):
                models[name] = combine(models["molformer"], models["ecfp"])
            timings[name].append(time.time() - t0)
        for name in FITS:
            xy = np.asarray(models[name].embedding_, dtype=np.float32)
            coords[f"{name}_r{r}"] = xy
            vals = scorer.score_map(xy)
            for m in METRICS:
                results[name][m].append(vals[m])
            print(
                f"  repeat {r}  {name:12s} [{timings[name][-1]:5.0f}s] "
                + "  ".join(f"{m} {vals[m]:.3f}" for m in METRICS),
                flush=True,
            )
        del models
        gc.collect()
        np.savez(coords_path, **coords)

    go, lines = decide(results, args.repeats)
    meta = {
        "dataset": slug,
        "n": n,
        "total": total,
        "queries": len(queries),
        "repeats": args.repeats,
        "seed": args.seed,
        "umap": umap.__version__,
        "minutes": (time.time() - t_start) / 60,
        "scaffold_ceiling": scorer.scaffold_ceiling,
        "fit_seconds": {k: v for k, v in timings.items()},
    }
    out_dir = data.data_root() / "benchmark" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    md = report_md(slug, meta, refs, context, results, go, lines)
    (out_dir / "pilot_merged_graph.md").write_text(md)
    (out_dir / "pilot_merged_graph.json").write_text(
        json.dumps({"meta": meta, "references": refs, "context": context, "fits": results, "go": go}, indent=2)
    )
    print("\n" + md, flush=True)
    print(f"report: {out_dir / 'pilot_merged_graph.md'}\ncoordinates: {coords_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
