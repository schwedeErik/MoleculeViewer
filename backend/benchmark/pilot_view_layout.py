"""Pilot: rearrange the molecules of one view, near their map positions or from scratch?

The viewer's "Move similar ones together" lays out the (at most 2,000) molecules on screen again
from their vectors. It starts from the map and a spring pulls every dot back towards its old
place. This pilot measures what the spring costs and what it saves, on random views of the map:

* ``map``: the map as it is
* ``ours``: the viewer's own code (spring 0.3) as it was at the time of this pilot, kept in
  ``view_layout_umap.ts``. The viewer has since changed to another push and live rounds.
* ``spring s``: the same code with another spring; ``spring 0`` has none
* ``umap from map``: umap-learn, started from the map positions
* ``fresh umap``: umap-learn with its default (spectral) start

All get the same input: the vectors the browser loads (64 numbers then, 256 now) and their exact 15 nearest
neighbours. A view is a square around a random molecule with 2,000 or 20,000 molecules in it, of
which the viewer shows the first 2,000 in random order.

Measures per view, averaged over three random seeds:

* ``together``: share of a molecule's 15 most similar molecules (cosine on the full 768-D
  embeddings, among the 2,000) that are also among its 15 nearest dots
* ``move``: median distance between a dot's old and new place, in % of the view's width
* ``order``: for random pairs of dots, how often left/right and above/below stay as they were
  (50% is chance)

A umap-learn layout has no fixed place on screen. It is turned, mirrored, shifted and scaled to the
map's spread so that it fits the map as well as possible, which favours it. The viewer's layouts
are taken as they are.

Fixed before the first run, for the views of ``new`` (never used to choose a setting): the spring
is worth it if ``ours`` reaches at least 80% of the gain in ``together`` that ``fresh umap`` has
over the map, with at most half its ``move``.

Needs the map's vector files (``scripts/build_vector_tiles.py``) and Node. Run from ``backend/``:

    python -m benchmark.pilot_view_layout --dataset chembl_mf

Writes ``data/benchmark/<slug>/pilot_view_layout.md`` and ``.json``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import struct
import subprocess
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
K = 15
SHOWN = 2000
IN_VIEW = (2_000, 20_000)
SEEDS = (1, 2, 3)
SPRINGS = (0.0, 0.03, 0.1, 0.3, 1.0)
OURS = 0.3
MIN_GAIN = 0.8
MAX_MOVE = 0.5
# Name, seed of the random centres, centres drawn, centres used. The first set served to compare
# grouping methods and to check the layout code.
VIEW_SETS = (("earlier", 7, 40, 6), ("new", 2026, 12, 12))
CHUNK, DIM = 2048, 768

NODE = """
const fs = require('fs');
const { nearest, arrange } = require(process.argv[2]);
const read = (f, A) => { const b = fs.readFileSync(f); return new A(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const { views, springs, seeds } = JSON.parse(process.argv[3]);
const ms = [];
for (const v of views) {
  const vec = read(v + '.i8', Int8Array), xy = read(v + '.xy', Float32Array);
  const near = nearest(vec, xy.length / 2, (2 * vec.length) / xy.length);
  fs.writeFileSync(v + '.near', Buffer.from(near.index.buffer));
  for (const spring of springs) for (const seed of seeds) {
    const t = performance.now();
    const out = arrange(near, xy, spring, seed);
    ms.push(performance.now() - t);
    fs.writeFileSync(`${v}.s${spring}.${seed}`, Buffer.from(out.buffer));
  }
}
console.log(JSON.stringify(ms));
"""


def load_vectors(app: Path):
    """Positions, ranks and int8 vectors of all molecules, in shuffled order."""
    index = json.loads((app / "vectors/shuffled/index.json").read_text())
    n, dims = index["count"], index["dims"]
    xy, rank, vec = np.empty((n, 2), np.float32), np.empty(n, np.int64), np.empty((n, dims), np.int8)

    def read(node):
        z, x, y = node[:3]
        raw = gzip.decompress((app / "vectors/shuffled" / f"{z}/{x}/{y}.vt.gz").read_bytes())
        m, d = struct.unpack_from("<II", raw, 4)
        ix, rk = np.frombuffer(raw, "<u4", 2 * m, 12).reshape(2, m)
        xy[ix] = np.frombuffer(raw, "<f4", 2 * m, 12 + 8 * m).reshape(2, m).T
        rank[ix] = rk
        vec[ix] = np.frombuffer(raw, np.int8, d * m, 12 + 16 * m).reshape(d, m).T

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(read, index["nodes"]))
    return xy, rank, vec


def most_similar(app: Path, rows: np.ndarray) -> np.ndarray:
    """The K most similar molecules of each row by cosine on the full embeddings."""
    emb = np.empty((len(rows), DIM), np.float32)
    for c in np.unique(rows // CHUNK):
        at = np.flatnonzero(rows // CHUNK == c)
        chunk = np.memmap(app / "embeddings" / f"{c}.f16", dtype="<f2", mode="r").reshape(-1, DIM)
        emb[at] = chunk[rows[at] % CHUNK]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -9)
    return np.argpartition(-sim, K, axis=1)[:, :K]


def make_views(app: Path, folder: str, limit: int | None = None) -> list[tuple[str, str, int, float]]:
    """Write every view's positions, vectors and most similar molecules; returns file stem, set, molecules in view, width."""
    pos, rank, vec = load_vectors(app)
    jobs = []
    for name, seed, drawn, used in VIEW_SETS:
        for c in np.random.default_rng(seed).choice(len(pos), drawn, replace=False)[: limit or used]:
            away = np.abs(pos - pos[c]).max(1)
            for n in IN_VIEW:
                half = np.partition(away, n - 1)[n - 1]
                rows = np.flatnonzero(away <= half)[:SHOWN]
                stem = f"{folder}/{name}{len(jobs)}"
                pos[rows].tofile(f"{stem}.xy")
                vec[rows].tofile(f"{stem}.i8")
                most_similar(app, rank[rows] - 1).astype(np.int64).tofile(f"{stem}.similar")
                jobs.append((stem, name, n, 2 * float(half)))
    return jobs


def fit_to_map(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    """Turn, mirror, shift and scale a layout to lie as close to the map as it can at equal spread."""
    a, b = new - new.mean(0), old - old.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    return a @ (u @ vt) * np.sqrt((b**2).sum() / (a**2).sum()) + old.mean(0)


def measure(new: np.ndarray, old: np.ndarray, similar: np.ndarray, width: float) -> dict[str, float]:
    from scipy.spatial import cKDTree

    near = cKDTree(new).query(new, k=K + 1)[1]
    rows = np.arange(len(new))[:, None]
    near = np.where(near == rows, -1, near)
    # A dot can be missing from its own list when others share its position: drop the last then.
    near[(near >= 0).all(1), -1] = -1
    hits = (similar[:, :, None] == near[:, None, :]).any(2).mean()
    i, j = np.random.default_rng(0).integers(0, len(new), (2, 40_000))
    a, b = old[i] - old[j], new[i] - new[j]
    known = a != 0
    dist = np.linalg.norm(new - old, axis=1)
    return {
        "together": float(hits),
        "move": float(np.median(dist) / width),
        "move_p90": float(np.quantile(dist, 0.9) / width),
        "order": float((np.sign(a) == np.sign(b))[known].mean()),
    }


def run_view(job) -> dict:
    """All layouts of one view; umap-learn runs here, the viewer's layouts are read from files."""
    import umap

    warnings.filterwarnings("ignore")
    stem, name, in_view, width = job
    old = np.fromfile(f"{stem}.xy", np.float32).reshape(-1, 2).astype(np.float64)
    vec = np.fromfile(f"{stem}.i8", np.int8).reshape(len(old), -1).astype(np.float32)
    similar = np.fromfile(f"{stem}.similar", np.int64).reshape(-1, K)
    near = np.fromfile(f"{stem}.near", np.int32).reshape(-1, K)
    # umap-learn counts the molecule itself as its first neighbour.
    index = np.ascontiguousarray(np.column_stack([np.arange(len(old)), near]).astype(np.int32))
    dist = np.ascontiguousarray(np.linalg.norm(vec[index] - vec[:, None], axis=2).astype(np.float32))

    runs: dict[str, list] = {"map": [measure(old, old, similar, width)]}
    for s in SPRINGS:
        layouts = [np.fromfile(f"{stem}.s{s:g}.{seed}", np.float32).reshape(-1, 2) for seed in SEEDS]
        runs[f"spring {s:g}"] = [measure(xy.astype(np.float64), old, similar, width) for xy in layouts]
        runs[f"spring {s:g}, fitted"] = [measure(fit_to_map(xy, old), old, similar, width) for xy in layouts]
    seconds = []
    for label, init in (("umap from map", old.astype(np.float32)), ("fresh umap", "spectral")):
        runs[label] = []
        for seed in SEEDS:
            t = time.perf_counter()
            xy = umap.UMAP(
                n_neighbors=K + 1, init=init, random_state=seed, n_jobs=1, precomputed_knn=(index, dist)
            ).fit_transform(vec)
            seconds.append(time.perf_counter() - t)
            runs[label].append(measure(fit_to_map(xy.astype(np.float64), old), old, similar, width))
    means = {k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in runs.items()}
    return {"set": name, "in_view": in_view, "umap_seconds": float(np.median(seconds)), "layouts": means}


def interval(values: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval of the mean over views."""
    pick = np.random.default_rng(0).integers(0, len(values), (10_000, len(values)))
    return tuple(np.quantile(values[pick].mean(1), [0.025, 0.975]))


def report(views: list[dict], meta: dict) -> str:
    labels = ["map", *(f"spring {s:g}" for s in SPRINGS[::-1]), "umap from map", "fresh umap"]
    get = lambda rows, label, m: np.array([v["layouts"][label][m] for v in rows])
    out = [f"# View layout pilot ({meta['dataset']})", "", __doc__.split("\n\n", 1)[1].split("Needs the map's")[0].strip(), ""]
    for name, *_ in VIEW_SETS[::-1]:
        for n in (*IN_VIEW, None):
            rows = [v for v in views if v["set"] == name and n in (v["in_view"], None)]
            title = f"{n:,} in view" if n else "both zoom levels"
            out += [f"## `{name}` views, {title} ({len(rows)} views)", "",
                    "| layout | together | move (median) | move (90th percentile) | order |", "|---|---|---|---|---|"]
            for label in labels:
                shown = f"**{label} (ours)**" if label == f"spring {OURS:g}" else label
                t, mv, p, o = (get(rows, label, m) for m in ("together", "move", "move_p90", "order"))
                out.append(f"| {shown} | {t.mean():.1%} | {mv.mean():.1%} | {p.mean():.1%} | {o.mean():.1%} |")
            out.append("")
    new = [v for v in views if v["set"] == "new"]
    ours, base = f"spring {OURS:g}", get(new, "map", "together")
    gain = (get(new, ours, "together") - base).mean() / (get(new, "fresh umap", "together") - base).mean()
    move = get(new, ours, "move").mean() / get(new, "fresh umap", "move").mean()
    ok = gain >= MIN_GAIN and move <= MAX_MOVE
    out += ["## Decision", "", f"`ours` reaches {gain:.0%} of the gain of `fresh umap` (needed: {MIN_GAIN:.0%}) "
            f"with {move:.0%} of its movement (allowed: {MAX_MOVE:.0%}): **{'PASS' if ok else 'FAIL'}**.", "",
            "Paired differences over the new views, `ours` minus the other, with 95% bootstrap intervals:", "",
            "| compared with | together (points) | views where ours is higher | move (points) |", "|---|---|---|---|"]
    for label in ("map", "spring 0", "umap from map", "fresh umap"):
        d, m = (get(new, ours, k) - get(new, label, k) for k in ("together", "move"))
        (a, b), (c, e) = interval(d), interval(m)
        out.append(f"| {label} | {100 * d.mean():+.1f} ({100 * a:+.1f} to {100 * b:+.1f}) | {(d > 0).sum()} of {len(d)} "
                   f"| {100 * m.mean():+.1f} ({100 * c:+.1f} to {100 * e:+.1f}) |")
    return "\n".join([*out, ""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="chembl_mf")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--limit", type=int, help="views per set and zoom level, for a quick test (writes nothing)")
    args = ap.parse_args()
    app = ROOT / "data/maps" / args.dataset / "app"
    start = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        jobs = make_views(app, tmp, args.limit)
        print(f"{len(jobs)} views ready, {time.time() - start:.0f} s", flush=True)
        subprocess.run(["npx", "esbuild", str(ROOT / "backend/benchmark/view_layout_umap.ts"), "--format=cjs", f"--outfile={tmp}/layout.cjs",
                        "--log-level=error"], cwd=ROOT / "frontend", check=True)
        spec = {"views": [j[0] for j in jobs], "springs": SPRINGS, "seeds": SEEDS}
        done = subprocess.run(["node", "-e", NODE, "x", f"{tmp}/layout.cjs", json.dumps(spec)],
                              check=True, capture_output=True, text=True)
        print(f"viewer layouts done, {time.time() - start:.0f} s", flush=True)
        os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        views = []
        with ProcessPoolExecutor(args.workers) as pool:
            for v in pool.map(run_view, jobs):
                views.append(v)
                print(f"view {len(views)}/{len(jobs)}, {time.time() - start:.0f} s", flush=True)
    meta = {"dataset": args.dataset, "seeds": SEEDS, "view_sets": VIEW_SETS,
            "viewer_ms": float(np.median(json.loads(done.stdout)))}
    text = report(views, meta)
    print(text.split("## `new`", 1)[1] if args.limit is None else text)
    if args.limit is None:
        out = ROOT / "data/benchmark" / args.dataset
        (out / "pilot_view_layout.md").write_text(text)
        (out / "pilot_view_layout.json").write_text(json.dumps({**meta, "views": views}, indent=1))


if __name__ == "__main__":
    main()
