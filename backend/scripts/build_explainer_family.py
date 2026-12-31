"""Build the last scenes of the explainer: aspirin's group, grouped again and arranged.

What the page shows there is what the app does. This runs the app's own code
(frontend/src/untangle/) on the molecules that "Group selected" would take: the
first ones of aspirin's group to load, a random sample of it, and aspirin itself.
The app arranges on the graphics card, so that part runs in Chrome. Only the
neighbours are looked up here, by comparing all pairs. The app also has a faster
method for groups on the graphics card, so its groups can differ a little.

    python -m scripts.build_explainer_family

The captions in frontend/src/explainer/ScrollStage.tsx name the numbers this prints.

Run build_explainer_data and build_explainer_molecule first. Needs Chrome, a
graphics card, Node and the frontend's packages. Writes to frontend/public/explainer/:
  <slug>-family.bin   int16 x, y on the map, then int16 x, y after arranging (in the
                      sample's frame), then the smaller group of each molecule (uint8);
                      aspirin is the first
  <slug>-family.json  counts, and the share of similar molecules side by side
"""

from __future__ import annotations

import argparse
import base64
import gzip
import html
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from scripts.build_explainer_data import DATASET, in_frame, load_groups, load_tiles, map_dir, public_dir, repo_root

COUNT = 20_000
ROUNDS = 400  # as many as the app does
K = 15

# The app arranges on the graphics card, which only a browser offers: this runs in Chrome.
PAGE = """
import { findGroups } from './groups';
import { GpuArranger } from './gpuArranger';
import { BALANCED, neighboursShown, pullsFor } from './layout';
const { near, dist2, vec, xy, dims, k, rounds } = (window as any).input;
const bytes = (text: string) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer;
const text = (array: Float32Array | Uint8Array) => Array.from(new Uint8Array(array.buffer), (b) => b.toString(16).padStart(2, '0')).join('');
let out: object;
try {
  const neighbours = { index: new Int32Array(bytes(near)), dist2: new Float64Array(bytes(dist2)), k };
  const [vectors, home] = [new Int8Array(bytes(vec)), new Float32Array(bytes(xy))];
  const { of, sizes } = findGroups(neighbours, vectors, dims);
  const arranger = new GpuArranger(neighbours, vectors, dims, home, pullsFor(BALANCED));
  while (arranger.rounds < rounds) arranger.advance();
  const places = arranger.settled();
  out = { sizes, of: text(Uint8Array.from(of)), places: text(places), before: neighboursShown(neighbours, home), after: neighboursShown(neighbours, places) };
} catch (e) {
  out = { error: String(e) };
}
document.body.textContent = `<<${JSON.stringify(out)}>>`;
"""


def vectors(slug: str, rows: np.ndarray) -> np.ndarray:
    """Vectors of some molecules, given by their place in the load order."""
    root = map_dir(slug) / "vectors" / "shuffled"
    index = json.loads((root / "index.json").read_text())
    assert index["format"] == "vtile-v1" and index["bits"] == 8
    out, found = np.empty((len(rows), index["dims"]), np.int8), np.zeros(len(rows), bool)
    order = np.argsort(rows)
    for z, x, y, _, first in index["nodes"]:
        if first > rows.max():
            continue
        raw = gzip.decompress((root / index["path"].format(z=z, x=x, y=y)).read_bytes())
        n = struct.unpack_from("<I", raw, 4)[0]
        ix = np.frombuffer(raw, "<u4", n, 12)
        at = np.minimum(np.searchsorted(rows[order], ix), len(rows) - 1)
        hit = rows[order][at] == ix
        columns = np.frombuffer(raw, np.int8, offset=12 + 16 * n).reshape(index["dims"], n)
        out[order[at[hit]]] = columns[:, hit].T
        found[order[at[hit]]] = True
    assert found.all()
    return out


def neighbours(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The K most similar molecules of each one, closest first, and their squared distances."""
    v = vec.astype(np.float32)
    size = (v * v).sum(axis=1)
    index, dist2 = np.empty((len(v), K), np.int32), np.empty((len(v), K))
    for start in range(0, len(v), 1000):
        rows = np.arange(start, min(start + 1000, len(v)))
        d = size[rows, None] + size - 2 * (v[rows] @ v.T)
        d[np.arange(len(rows)), rows] = np.inf
        near = np.argpartition(d, K, axis=1)[:, :K]
        by = np.take_along_axis(d, near, axis=1)
        order = np.argsort(by, axis=1, kind="stable")
        index[rows], dist2[rows] = np.take_along_axis(near, order, axis=1), np.take_along_axis(by, order, axis=1)
    return index, dist2


def run_app(**values) -> dict:
    """Run PAGE in Chrome with these values; arrays arrive as their bytes."""
    chrome = os.environ.get("CHROME") or next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))), None)
    if chrome is None:
        raise SystemExit("Chrome or Chromium not found; set CHROME")
    given = {k: base64.b64encode(v.tobytes()).decode() if isinstance(v, np.ndarray) else v for k, v in values.items()}
    untangle = repo_root() / "frontend" / "src" / "untangle"
    code = subprocess.run(["npx", "--no-install", "esbuild", "--bundle", "--platform=browser", "--format=iife", "--loader=ts", "--log-level=error"],
                          input=PAGE, text=True, cwd=untangle, check=True, capture_output=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(f"<!doctype html><meta charset=utf-8><body><script>window.input={json.dumps(given)}</script><script>{code.replace('</script', '<\\/script')}</script>")
        dom = subprocess.run([chrome, "--headless=new", f"--user-data-dir={tmp}/profile", "--no-first-run", "--enable-gpu", "--dump-dom", page.as_uri()],
                             text=True, check=True, capture_output=True).stdout
    found = json.loads(html.unescape(dom[dom.index("&lt;&lt;") : dom.index("&gt;&gt;")]).removeprefix("<<"))
    if "error" in found:
        raise SystemExit(f"{found['error']} (this needs a graphics card)")
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--count", type=int, default=COUNT)
    args = ap.parse_args()

    out = public_dir()
    meta = json.loads((out / f"{args.dataset}-sample.json").read_text())
    aspirin = json.loads((out / "molecule.json").read_text())["map"]
    assert aspirin["dataset"] == args.dataset, "rerun build_explainer_molecule"
    xy, rank = load_tiles(args.dataset)
    of, _ = load_groups(args.dataset)
    members = np.flatnonzero(of[rank - 1] == aspirin["group"])
    own = np.flatnonzero(rank == aspirin["rank"])
    rows = np.concatenate([own, members[members != own[0]][: args.count - 1]])
    vec, places = vectors(args.dataset, rows), in_frame(xy[rows], meta["frame"]).astype(np.float32)
    index, dist2 = neighbours(vec)

    found = run_app(near=index, dist2=dist2, vec=vec, xy=places, dims=vec.shape[1], k=K, rounds=ROUNDS)
    after = np.frombuffer(bytes.fromhex(found["places"]), np.float32).reshape(-1, 2)
    small = bytes.fromhex(found["of"])

    q = [np.rint(np.clip(p * meta["scale"], -32768, 32767)).astype(np.int16) for p in (places, after)]
    path = out / f"{args.dataset}-family.bin"
    path.write_bytes(q[0].tobytes() + q[1].tobytes() + small)
    info = {"dataset": args.dataset, "count": len(rows), "of": len(members), "scale": meta["scale"], "rounds": ROUNDS,
            "sizes": found["sizes"], "before": round(found["before"], 4), "after": round(found["after"], 4)}
    path.with_suffix(".json").write_text(json.dumps(info) + "\n")
    print(f"{len(rows):,} of {len(members):,} in {len(found['sizes'])} groups {found['sizes']}; "
          f"side by side {found['before']:.1%} -> {found['after']:.1%} -> {path} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
