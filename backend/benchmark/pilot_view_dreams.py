"""Pilot: the viewer's rearranging against DREAMS, the closest published method.

DREAMS (Kury, Kobak, Damrich, TMLR 2026, https://arxiv.org/abs/2508.13747) is t-SNE with a pull
towards a reference layout. The authors use PCA or MDS as reference; here it is the map, so DREAMS
solves the same task as the viewer's "Move similar ones together". Views, input and measures are
those of ``pilot_view_layout``, whose results for the viewer's layout are read from its ``.json``.

DREAMS runs as published (branch ``tp``, tag ``tmlr``, openTSNE defaults) with three settings of
ours: exact neighbours, FFT-approximated repulsion, and the map as reference and, shrunk, as start. The published code needs one fix to run at all: ``fit`` passes an
argument ``X`` that the optimiser does not accept. It also multiplies the pull by lambda twice, so
its lambda is weaker than in the paper; the test covers many values, so this only shifts them.
A layout is scaled and turned to fit the map before its movement is measured, as for umap-learn.

The perplexity is chosen on ``earlier`` views (3 places, both zoom levels). Fixed before the first run on the ``new`` views:
DREAMS is the better layout if, at the movement of the viewer's layout (spring 0.3) in each view,
it brings more similar molecules together, with the 95% bootstrap interval over the 12 places
above 0. Values between two lambdas are interpolated; no movement at all gives the map.

Needs an environment with DREAMS (https://github.com/berenslab/DREAMS, it replaces openTSNE),
numpy and scipy, and ``pilot_view_layout.json``. Run from ``backend/`` (about 40 minutes on 5 cores):

    python -m benchmark.pilot_view_dreams --dataset chembl_mf

Writes ``data/benchmark/<slug>/pilot_view_dreams.md`` and ``.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .pilot_view_layout import IN_VIEW, K, OURS, ROOT, fit_to_map, make_views, measure

PERPLEXITIES = (5, 15, 30)
CHOOSE = (0.1, 0.2, 0.4)
CHOOSE_VIEWS = 3 * len(IN_VIEW)
LAMBDAS = (0.0, 0.1, 0.15, 0.2, 0.3, 0.45)
SPRINGS = (1.0, 0.3, 0.1)


def run(job) -> dict:
    from openTSNE import TSNE

    (stem, name, in_view, width), perplexity, lam = job
    old = np.fromfile(f"{stem}.xy", np.float32).reshape(-1, 2).astype(np.float64)
    vec = np.fromfile(f"{stem}.i8", np.int8).reshape(len(old), -1).astype(np.float64)
    similar = np.fromfile(f"{stem}.similar", np.int64).reshape(-1, K)
    start = old - old.mean(0)
    start *= 1e-4 / start[:, 0].std()
    t = time.perf_counter()
    tsne = TSNE(
        perplexity=perplexity, initialization=start, neighbors="exact", negative_gradient_method="fft",
        regularization=True, reg_lambda=lam, reg_embedding=start, n_jobs=1,
    )
    prepare = tsne.prepare_initial

    def without_x(*args, **kwargs):
        embedding = prepare(*args, **kwargs)
        embedding.gradient_descent_params.pop("X", None)
        return embedding

    tsne.prepare_initial = without_x
    xy = np.asarray(tsne.fit(vec), dtype=np.float64)
    seconds = time.perf_counter() - t
    return {"view": stem.rsplit("/", 1)[1], "set": name, "in_view": in_view, "perplexity": perplexity, "lambda": lam,
            "seconds": seconds, "map": measure(old, old, similar, width)["together"],
            **measure(fit_to_map(xy, old), old, similar, width)}


def at_movement(runs: list[dict], move: float) -> float:
    """What DREAMS reaches in one view at a given movement, interpolated between its runs."""
    points = sorted([(0.0, runs[0]["map"]), *((r["move"], r["together"]) for r in runs)])
    return float(np.interp(move, *zip(*points)))


def differences(runs: list[dict], ours: list[dict], label: str) -> np.ndarray:
    """DREAMS minus the viewer's layout at equal movement, per view."""
    return np.array([
        at_movement([r for r in runs if r["view"] == v["view"]], v["layouts"][label]["move"])
        - v["layouts"][label]["together"] for v in ours
    ])


def interval(diff: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval of the mean; the two views of one place are drawn together."""
    places = diff.reshape(-1, len(IN_VIEW)).mean(1)
    pick = np.random.default_rng(0).integers(0, len(places), (10_000, len(places)))
    return tuple(np.quantile(places[pick].mean(1), [0.025, 0.975]))


def choose(runs: list[dict], ours: list[dict]) -> dict[int, float]:
    """Mean difference to the viewer's layout on the earlier views, per perplexity."""
    return {p: float(differences([r for r in runs if r["perplexity"] == p], ours, f"spring {OURS:g}").mean())
            for p in PERPLEXITIES}


def report(result: dict, pilot: list[dict]) -> str:
    runs = [r for r in result["runs"] if r["set"] == "new"]
    ours = [v for v in pilot if v["set"] == "new"]
    out = [f"# View layout against DREAMS ({result['dataset']})", "",
           __doc__.split("\n\n", 1)[1].split("Needs an environment")[0].strip(), "",
           "Difference to the viewer's layout at equal movement on the earlier views, in points: "
           + ", ".join(f"perplexity {p}: {100 * d:+.1f}" for p, d in result["choice"].items())
           + f". Used: **{result['perplexity']}**.", ""]
    for n in (*IN_VIEW, None):
        some, mine = ([r for r in rows if n in (r["in_view"], None)] for rows in (runs, ours))
        out += [f"## New views, {f'{n:,} in view' if n else 'both zoom levels'} ({len(mine)} views)", "",
                "| layout | together | move (median) | order |", "|---|---|---|---|"]
        rows = [(f"viewer, spring {s:g}", [v["layouts"][f"spring {s:g}"] for v in mine]) for s in SPRINGS]
        rows += [(f"DREAMS, lambda {lam:g}", [r for r in some if r["lambda"] == lam]) for lam in LAMBDAS[::-1]]
        rows += [(k, [v["layouts"][k] for v in mine]) for k in ("umap from map", "fresh umap")]
        for label, r in [("map", [v["layouts"]["map"] for v in mine]), *rows]:
            t, m, o = (np.mean([x[key] for x in r]) for key in ("together", "move", "order"))
            out.append(f"| {label} | {t:.1%} | {m:.1%} | {o:.1%} |")
        out.append("")
    out += ["## At equal movement", "", "DREAMS minus the viewer's layout, share brought together, in points:", "",
            "| at the movement of | both zoom levels (95% interval) | views where DREAMS is higher | "
            + " | ".join(f"{n:,} in view" for n in IN_VIEW) + " |", "|---|---|---|---|---|"]
    for s in SPRINGS:
        d = differences(runs, ours, f"spring {s:g}")
        low, high = interval(d)
        by_zoom = " | ".join(f"{100 * d[[v['in_view'] == n for v in ours]].mean():+.1f}" for n in IN_VIEW)
        out.append(f"| spring {s:g} | {100 * d.mean():+.1f} ({100 * low:+.1f} to {100 * high:+.1f}) "
                   f"| {(d > 0).sum()} of {len(d)} | {by_zoom} |")
    d = differences(runs, ours, f"spring {OURS:g}")
    verdict = "DREAMS is the better layout" if interval(d)[0] > 0 else "DREAMS is not shown to be better"
    seconds = np.median([r["seconds"] for r in runs])
    out += ["", f"By the rule fixed beforehand: **{verdict}** at equal movement.", "",
            f"Time per view: DREAMS {seconds:.0f} s (one core, with {result['workers']} runs at a time), "
            f"the viewer's layout {result['viewer_ms'] / 1000:.1f} s.", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="chembl_mf")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    folder = ROOT / "data/benchmark" / args.dataset
    pilot = json.loads((folder / "pilot_view_layout.json").read_text())
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    start = time.time()
    runs: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        views = make_views(ROOT / "data/maps" / args.dataset / "app", tmp)
        for view, v in zip(views, pilot["views"], strict=True):
            v["view"] = view[0].rsplit("/", 1)[1]

        def work(jobs: list) -> None:
            with ProcessPoolExecutor(args.workers) as pool:
                for i, r in enumerate(pool.map(run, jobs), 1):
                    v = next(v for v in pilot["views"] if v["view"] == r["view"])
                    assert abs(v["layouts"]["map"]["together"] - r["map"]) < 1e-9, "not the views of pilot_view_layout"
                    runs.append(r)
                    if i % 10 == 0 or i == len(jobs):
                        print(f"{i}/{len(jobs)} runs, {time.time() - start:.0f} s", flush=True)

        earlier = [v for v in views if v[1] == "earlier"][:CHOOSE_VIEWS]
        work([(v, p, lam) for v in earlier for p in PERPLEXITIES for lam in CHOOSE])
        choice = choose(runs, [v for v in pilot["views"] if v["set"] == "earlier"][:CHOOSE_VIEWS])
        best = max(choice, key=choice.get)
        print(f"earlier views: {choice}, using perplexity {best}", flush=True)
        work([(v, best, lam) for v in views if v[1] == "new" for lam in LAMBDAS])
    result = {"dataset": args.dataset, "choice": choice, "perplexity": best, "workers": args.workers,
              "viewer_ms": pilot["viewer_ms"], "runs": runs}
    (folder / "pilot_view_dreams.json").write_text(json.dumps(result, indent=1))
    text = report(result, pilot["views"])
    (folder / "pilot_view_dreams.md").write_text(text)
    print(text.split("## New views", 1)[1])


if __name__ == "__main__":
    main()
