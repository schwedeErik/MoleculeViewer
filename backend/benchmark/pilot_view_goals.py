"""Pilot: do the viewer's three sliders do what they say?

"Move similar ones together" has a slider for each goal: similar molecules side by side (``near``),
an overall arrangement by similarity (``overall``), and dots that stay near their place on the map
(``stay``). Each sets the strength of one pull in ``frontend/src/untangle/layout.ts``, from 8 times
weaker to 8 times stronger than in the middle. The goals compete, so only the differences count.

Views and the measures ``together`` and ``move`` are those of ``pilot_view_layout``, ``triples`` that
of ``pilot_view_global``. A slider's own measure: ``near``: together, ``overall``: triples, ``stay``:
move (less is better). Layouts are stopped at round 100.

The factor 8 was chosen on views of the set ``earlier``. Fixed before the first run on the 24 views
of ``new``:

* A slider works if its own measure gets better with each of the four steps from 0 to 1 (means over
  the views, the other two in the middle), and from 0 to 1 in at least 22 of the 24 views.
* Changing a slider while the dots move works if 100 rounds after a change at round 200 (from all in
  the middle) each measure is on average within 2 points of a layout that had this setting from the start.

Run from ``backend/`` (about 4 minutes on 6 cores):

    python -m benchmark.pilot_view_goals --dataset chembl_mf

Writes ``data/benchmark/<slug>/pilot_view_goals.md`` and ``.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.distance import cdist

from benchmark import pilot_view_layout as base
from benchmark.pilot_view_layout import K, ROOT, make_views, measure

GOALS = ("near", "overall", "stay")
OWN = {"near": ("together", 1), "overall": ("triples", 1), "stay": ("move", -1)}
PLACES = (0, 0.25, 0.5, 0.75, 1)
LIVE = (("near", 0), ("overall", 1), ("stay", 0), ("stay", 1))
MIDDLE = dict.fromkeys(GOALS, 0.5)
NODE = """
const fs = require('fs');
const { nearest, pullsFor, Arranger } = require(process.argv[2]);
const read = (f, A) => { const b = fs.readFileSync(f); return new A(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const v = process.argv[3];
const vec = read(v + '.i8', Int8Array), xy = read(v + '.xy', Float32Array);
const near = nearest(vec, xy.length / 2, (2 * vec.length) / xy.length);
for (const [name, first, goals] of JSON.parse(process.argv[4])) {
  const layout = new Arranger(near, vec, (2 * vec.length) / xy.length, xy, pullsFor(first ?? goals));
  if (first) {
    while (layout.rounds < 200) layout.advance();
    layout.weigh(pullsFor(goals));
  }
  for (let r = 0; r < 100; r++) layout.advance();
  fs.writeFileSync(`${v}.${name}`, Buffer.from(layout.settled().buffer));
}
"""


def settings() -> list[tuple[str, dict | None, dict]]:
    """Name, goals until round 200 (None: the same from the start), goals."""
    out = [("all 0.5", None, MIDDLE)]
    out += [(f"{goal} {p}", None, {**MIDDLE, goal: p}) for goal in GOALS for p in PLACES if p != 0.5]
    return out + [(f"{goal} {p}, live", MIDDLE, {**MIDDLE, goal: p}) for goal, p in LIVE]


def run_view(job) -> dict:
    (stem, _, in_view, width), code = job
    subprocess.run(["node", "-e", NODE, "x", code, stem, json.dumps(settings())], check=True)
    read = lambda name: np.fromfile(f"{stem}.{name}", np.float32).reshape(-1, 2).astype(np.float64)
    old = read("xy")
    n = len(old)
    similar = np.fromfile(f"{stem}.similar", np.int64).reshape(-1, K)
    true = cdist(*[np.fromfile(f"{stem}.i8", np.int8).reshape(n, -1).astype(np.float32)] * 2)
    a, b, c = np.random.default_rng(0).integers(0, n, (3, 100_000))
    ok = (a != b) & (a != c) & (b != c)
    a, b, c = a[ok], b[ok], c[ok]
    out = {}
    for name, xy in {"map": old, **{name: read(name) for name, *_ in settings()}}.items():
        far = lambda i, j: np.linalg.norm(xy[i] - xy[j], axis=1)
        m = measure(xy, old, similar, width)
        out[name] = {
            "together": m["together"],
            "triples": float(((true[a, b] < true[a, c]) == (far(a, b) < far(a, c))).mean()),
            "move": m["move"],
        }
    return {"in_view": in_view, "layouts": out}


def report(views: list[dict], dataset: str) -> str:
    get = lambda label, key: 100 * np.array([v["layouts"][label][key] for v in views])
    keys = ("together", "triples", "move")
    out = [f"# The three sliders of a rearranged view ({dataset})", "", *__doc__.split("\n")[2:-7], "## Results", "",
           f"Means over the {len(views)} new views.", "", "| sliders | together | triples | move (median) |", "|---|---|---|---|"]
    for label in views[0]["layouts"]:
        out.append(f"| {label} | " + " | ".join(f"{get(label, key).mean():.1f}%" for key in keys) + " |")
    out += ["", "## Decision", ""]
    for goal, (key, sign) in OWN.items():
        steps = [sign * get("all 0.5" if p == 0.5 else f"{goal} {p}", key) for p in PLACES]
        better = int((steps[-1] > steps[0]).sum())
        gains = np.diff([s.mean() for s in steps])
        ok = (gains > 0).all() and better >= 22 / 24 * len(views)
        out.append(f"* `{goal}`: {key} better by {', '.join(f'{g:+.1f}' for g in gains)} points per step, "
                   f"from 0 to 1 in {better} of {len(views)} views: **{'PASS' if ok else 'FAIL'}**")
    gaps = {f"{goal} {p}": [(get(f"{goal} {p}, live", key) - get(f"{goal} {p}", key)).mean() for key in keys] for goal, p in LIVE}
    for label, gap in gaps.items():
        out.append(f"* change to `{label}` while running: " + ", ".join(f"{key} {g:+.1f}" for key, g in zip(keys, gap)) +
                   f" points against the same setting from the start: **{'PASS' if np.abs(gap).max() < 2 else 'FAIL'}**")
    return "\n".join([*out, ""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="chembl_mf")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) * 3 // 4))
    ap.add_argument("--limit", type=int, help="places of the set `earlier` to use instead, for a quick test (writes nothing)")
    args = ap.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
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
        (out / "pilot_view_goals.md").write_text(text)
        (out / "pilot_view_goals.json").write_text(json.dumps({"dataset": args.dataset, "views": views}, indent=1))


if __name__ == "__main__":
    main()
