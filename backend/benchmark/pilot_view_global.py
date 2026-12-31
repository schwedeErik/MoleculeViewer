"""Pilot: does PaCMAP's mid-near pull give the rearranged view a better large-scale structure?

The viewer's "Move similar ones together" keeps the arrangement of the map, which says little about
how similar the groups in a view are. Its layout can now also pull molecules at a medium distance
together, the mid-near pairs of PaCMAP (Wang et al. 2021, https://jmlr.org/papers/v22/20-1061.html).
The settings, run with the viewer's own code (``frontend/src/untangle/layout.ts``):

* ``viewer, map``: no mid-near pull, as before
* ``viewer, between``: with it, and the same spring back to the map
* ``viewer, similar``: with it, and a weaker spring

Compared with ``fresh umap`` (umap-learn, defaults) and ``pacmap``: PaCMAP with its default
settings, written again in NumPy from the formulas and weights of its published code, because the
package is not installed here. Its one difference: a molecule can draw the same mid-near partner
twice. All get the vectors the browser loads (64 numbers then, 256 now).

Views and the measures ``together``, ``move`` and ``order`` are those of ``pilot_view_layout``.
Larger scales are judged against the same vectors:

* ``near 150``: share of a molecule's 150 most similar molecules that are among its 150 nearest dots
* ``triples``: for random triples, how often the molecule more similar to the first one is also
  nearer to it (50% is chance); PaCMAP's own measure for global structure

The settings were chosen on views of the set ``earlier``. Fixed before the first run on the 24
views of ``new``, for layouts stopped at round 100 and 95% bootstrap intervals over the 12 places:

* ``between`` is good if its ``triples`` are less than 2 points below ``fresh umap``, its
  ``together`` less than 1 point below ``viewer, map`` (both: whole interval), and it moves the
  dots at most half as far as ``fresh umap``.
* ``similar`` is good if its ``triples`` are less than 2 points below ``pacmap``, its ``together``
  less than 1 point below ``pacmap`` (both: whole interval), and it moves the dots less.

Run from ``backend/``:

    python -m benchmark.pilot_view_global --dataset chembl_mf

Writes ``data/benchmark/<slug>/pilot_view_global.md`` and ``.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.distance import cdist

from benchmark import pilot_view_layout as base
from benchmark.pilot_view_layout import K, ROOT, fit_to_map, make_views, measure

STOPS = {"map": (100,), "between": (20, 100, 400), "similar": (100,)}
# Strength of the pulls in ``layout.ts``; the viewer now has sliders for them (``pilot_view_goals``).
PULLS = {
    "map": {"near": 1, "middle": 0, "spring": 0.03},
    "between": {"near": 1, "middle": 0.01, "spring": 0.03},
    "similar": {"near": 1, "middle": 0.01, "spring": 0.005},
}
WIDE = 150
NODE = """
const fs = require('fs');
const { nearest, Arranger } = require(process.argv[2]);
const read = (f, A) => { const b = fs.readFileSync(f); return new A(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const v = process.argv[3];
const vec = read(v + '.i8', Int8Array), xy = read(v + '.xy', Float32Array);
const near = nearest(vec, xy.length / 2, (2 * vec.length) / xy.length);
fs.writeFileSync(v + '.near', Buffer.from(near.index.buffer));
const { STOPS, PULLS } = JSON.parse(process.argv[4]);
for (const [overall, stops] of Object.entries(STOPS)) {
  const layout = new Arranger(near, vec, (2 * vec.length) / xy.length, xy, PULLS[overall]);
  for (const stop of stops) {
    while (layout.rounds < stop) layout.advance();
    fs.writeFileSync(`${v}.${overall}.${stop}`, Buffer.from(layout.settled().buffer));
  }
}
"""


def pacmap(x: np.ndarray, seed=0, near=10, middle=5, further=20, phases=(100, 100, 250)) -> np.ndarray:
    n, rng = len(x), np.random.default_rng(seed)
    x = (x - x.min()) / (x.max() - x.min())
    x -= x.mean(0)
    dist = cdist(x, x)
    np.fill_diagonal(dist, np.inf)
    # Neighbours by distance scaled with how crowded both ends are.
    close = np.argsort(dist, 1)[:, : near + 50]
    d = np.take_along_axis(dist, close, 1)
    crowd = np.maximum(d[:, 3:6].mean(1), 1e-10)
    near_of = np.take_along_axis(close, np.argsort(d**2 / crowd[:, None] / crowd[close], 1)[:, :near], 1)
    mid_of, far_of = np.empty((n, middle), int), np.empty((n, further), int)
    for i in range(n):
        for c in range(middle):
            j = rng.choice(n - 1, 6, replace=False)
            j += j >= i
            mid_of[i, c] = j[np.argsort(dist[i, j])[1]]
        far_of[i] = rng.choice(np.setdiff1d(np.arange(n), np.r_[near_of[i], i]), further, replace=False)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    y = 0.01 * u[:, :2] * s[:2]
    m, v = np.zeros_like(y), np.zeros_like(y)

    def add(grad, partners, factor):
        i, j = np.repeat(np.arange(n), partners.shape[1]), partners.ravel()
        diff = y[i] - y[j]
        g = factor(1 + (diff**2).sum(1))[:, None] * diff
        for a in (0, 1):
            grad[:, a] += np.bincount(i, g[:, a], n) - np.bincount(j, g[:, a], n)

    for t in range(sum(phases)):
        if t < phases[0]:
            w_mid, w_near = 1000 + t / phases[0] * (3 - 1000), 2
        elif t < phases[0] + phases[1]:
            w_mid, w_near = 3, 3
        else:
            w_mid, w_near = 0, 1
        grad = np.zeros_like(y)
        add(grad, near_of, lambda d: w_near * 20 / (10 + d) ** 2)
        add(grad, mid_of, lambda d: w_mid * 20000 / (10000 + d) ** 2)
        add(grad, far_of, lambda d: -2 / (1 + d) ** 2)
        m += 0.1 * (grad - m)
        v += 0.001 * (grad**2 - v)
        y -= np.sqrt(1 - 0.999 ** (t + 1)) / (1 - 0.9 ** (t + 1)) * m / (np.sqrt(v) + 1e-7)
    return y


def run_view(job) -> dict:
    import umap

    warnings.filterwarnings("ignore")
    (stem, name, in_view, width), code = job
    subprocess.run(["node", "-e", NODE, "x", code, stem, json.dumps({"STOPS": STOPS, "PULLS": PULLS})], check=True)
    old = np.fromfile(f"{stem}.xy", np.float32).reshape(-1, 2).astype(np.float64)
    n = len(old)
    vec = np.fromfile(f"{stem}.i8", np.int8).reshape(n, -1).astype(np.float32)
    similar = np.fromfile(f"{stem}.similar", np.int64).reshape(-1, K)
    near = np.fromfile(f"{stem}.near", np.int32).reshape(-1, K)
    index = np.ascontiguousarray(np.column_stack([np.arange(n), near]).astype(np.int32))
    knn = np.ascontiguousarray(np.linalg.norm(vec[index] - vec[:, None], axis=2).astype(np.float32))

    layouts = {"map": old}
    for overall, stops in STOPS.items():
        for stop in stops:
            xy = np.fromfile(f"{stem}.{overall}.{stop}", np.float32).reshape(-1, 2)
            layouts[f"viewer, {overall}, round {stop}"] = xy.astype(np.float64)
    fresh = umap.UMAP(n_neighbors=K + 1, random_state=1, n_jobs=1, precomputed_knn=(index, knn)).fit_transform(vec)
    layouts["fresh umap"] = fit_to_map(fresh.astype(np.float64), old)
    layouts["pacmap"] = fit_to_map(pacmap(vec.astype(np.float64)), old)

    true = cdist(vec, vec)
    np.fill_diagonal(true, np.inf)
    rows = np.arange(n)[:, None]
    wide = np.zeros((n, n), bool)
    wide[rows, np.argpartition(true, WIDE, 1)[:, :WIDE]] = True
    a, b, c = np.random.default_rng(0).integers(0, n, (3, 100_000))
    ok = (a != b) & (a != c) & (b != c)
    a, b, c = a[ok], b[ok], c[ok]
    out = {}
    for label, xy in layouts.items():
        drawn = cdist(xy, xy)
        np.fill_diagonal(drawn, np.inf)
        out[label] = {
            **measure(xy, old, similar, width),
            "near_150": float(wide[rows, np.argpartition(drawn, WIDE, 1)[:, :WIDE]].mean()),
            "triples": float(((true[a, b] < true[a, c]) == (drawn[a, b] < drawn[a, c])).mean()),
        }
    return {"set": name, "in_view": in_view, "layouts": out}


def report(views: list[dict], dataset: str) -> str:
    get = lambda label, key: np.array([v["layouts"][label][key] for v in views])
    out = [f"# Large-scale structure of a rearranged view ({dataset})", "", *__doc__.split("\n")[2:-6], "## Results", "",
           f"Means over the {len(views)} new views.", "",
           "| layout | together | near 150 | triples | move (median) | order |", "|---|---|---|---|---|---|"]
    for label in views[0]["layouts"]:
        out.append(f"| {label} | " + " | ".join(
            f"{100 * get(label, key).mean():.1f}%" for key in ("together", "near_150", "triples", "move", "order")) + " |")

    def compare(ours, other, key):
        """Mean difference in points, and its interval over places (each has two views)."""
        d = 100 * (get(ours, key) - get(other, key))
        places = d.reshape(-1, 2).mean(1)
        draws = places[np.random.default_rng(0).integers(0, len(places), (10_000, len(places)))].mean(1)
        return d.mean(), *np.quantile(draws, [0.025, 0.975])

    out += ["", "## Decision", "", "Differences in points, with 95% intervals:", ""]
    for ours, target, close, share in (("between", "fresh umap", "viewer, map, round 100", 0.5), ("similar", "pacmap", "pacmap", 1)):
        label = f"viewer, {ours}, round 100"
        far, near = compare(label, target, "triples"), compare(label, close, "together")
        move = get(label, "move").mean() / get(target, "move").mean()
        ok = far[1] > -2 and near[1] > -1 and move < share + 1e-9
        out.append(f"* `{ours}`: triples {far[0]:+.1f} ({far[1]:+.1f} to {far[2]:+.1f}) against `{target}`; together {near[0]:+.1f} "
                   f"({near[1]:+.1f} to {near[2]:+.1f}) against `{close}`; {move:.0%} of the movement of `{target}`: "
                   f"**{'PASS' if ok else 'FAIL'}**")
    return "\n".join([*out, ""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="chembl_mf")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--limit", type=int, help="places of the set `earlier` to use instead, for a quick test (writes nothing)")
    args = ap.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    start = time.time()
    base.VIEW_SETS = tuple(s for s in base.VIEW_SETS if s[0] == ("earlier" if args.limit else "new"))
    with tempfile.TemporaryDirectory() as tmp:
        jobs = make_views(ROOT / "data/maps" / args.dataset / "app", tmp, args.limit)
        print(f"{len(jobs)} views ready, {time.time() - start:.0f} s", flush=True)
        code = f"{tmp}/layout.cjs"
        subprocess.run(["npx", "esbuild", "src/untangle/layout.ts", "--format=cjs", f"--outfile={code}", "--log-level=error"],
                       cwd=ROOT / "frontend", check=True)
        views = []
        with ProcessPoolExecutor(args.workers) as pool:
            for view in pool.map(run_view, [(job, code) for job in jobs]):
                views.append(view)
                print(f"view {len(views)}/{len(jobs)}, {time.time() - start:.0f} s", flush=True)
    text = report(views, args.dataset)
    print(text.split("## Results", 1)[1])
    if not args.limit:
        out = ROOT / "data/benchmark" / args.dataset
        (out / "pilot_view_global.md").write_text(text)
        (out / "pilot_view_global.json").write_text(json.dumps({"dataset": args.dataset, "stops": STOPS, "views": views}, indent=1))


if __name__ == "__main__":
    main()
