"""Group a whole map once, so the viewer can colour its overview by similarity.

"Show similar groups" works out the groups of the dots on screen in the browser, which takes at
most 20,000 of them. The view a map opens with has more. This script groups all molecules
beforehand: Leiden (the viewer's own code, ``frontend/src/untangle/groups.ts``) on the graph of
each molecule's 15 most similar ones. The viewer does the same for small views, and reaches the
same quality with a faster method on the graphics card for large ones. Here the neighbours come
from an approximate search (93 % right on ZINC 250k), and the smallest groups join the group they
are linked to most until ``--most`` are left, as many as the viewer has colours. Tiny groups without
a link to any other stay on top of that (10 on ChEMBL with fingerprints, 257 molecules in all).

Files, next to the map's tiles; the tile manifests get a ``group_store`` entry that points to them:

* ``groups/index.json``: ``groups`` lists the groups, largest first: size, rank of the most typical
  molecule, and the groups most similar to it, closest first
* ``groups/groups.u8.gz``: the group of each molecule, one byte each, in rank order from ``base`` on

Needs the vector files of the whole map (``scripts/build_vector_tiles.py`` without ``--rows``),
pynndescent, Node and the frontend's packages. On a laptop, ZINC 250k takes half a minute, the
1.4 million fingerprints of ChEMBL 4.5 minutes and 2.2 GB of memory, and the 2.3 million of ChEMBL
(MoLFormer) 7 minutes and 4.6 GB. Run from ``backend/``:

    python -m scripts.build_overview_groups ../data/maps/zinc250k_mf/app
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.build_vector_tiles import ORDERS, read_tree

FORMAT = "groups-v1"
FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
K = 15

NODE = """
const fs = require('fs');
const [, , code, dir, dims, most] = process.argv;
const read = (f, A) => { const b = fs.readFileSync(`${dir}/${f}`); return new A(b.buffer, b.byteOffset, b.length / A.BYTES_PER_ELEMENT); };
const { of, ...rest } = require(code).findGroups({ index: read('near', Int32Array), k: %d }, read('vec', Int8Array), +dims, +most);
fs.writeFileSync(`${dir}/of`, Uint8Array.from(of));
fs.writeFileSync(`${dir}/rest.json`, JSON.stringify(rest));
""" % K


def neighbours(vec: np.ndarray, jobs: int) -> np.ndarray:
    """The K most similar molecules of each one (n x K), without itself."""
    from pynndescent import NNDescent

    index = NNDescent(vec.astype(np.float32), n_neighbors=K + 1, n_jobs=jobs, random_state=1).neighbor_graph[0]
    # A molecule is not always first in its own list: others can have the very same vector.
    other = index != np.arange(len(vec))[:, None]
    other[other.all(axis=1), -1] = False
    near = index[other].reshape(-1, K)
    if near.min() < 0:
        raise SystemExit("the neighbour search did not find enough neighbours for every molecule")
    return near.astype("<i4")


def bundle(code: Path) -> None:
    """The viewer's grouping code as one file for Node."""
    subprocess.run(["npx", "--no-install", "esbuild", "src/untangle/groups.ts", "--bundle", "--platform=node", "--format=cjs",
                    f"--outfile={code.resolve()}", "--log-level=error"], cwd=FRONTEND, check=True)
    # A plain JavaScript array of more than 33 million entries turns into a slow and huge lookup
    # table. The Leiden library makes some with one entry per link; a typed array does the same job.
    library = code.read_text()
    slow = "new Array(this.nEdges)"
    if slow not in library:
        raise SystemExit("networkanalysis-ts changed: check how it stores the links of a network")
    code.write_text(library.replace(slow, "new Float64Array(this.nEdges)"))


def run_groups(folder: Path, code: Path, dims: int, most: int, memory_mb: int = 6144) -> tuple[bytes, dict]:
    """Group of every molecule and the list of groups, from the files ``near`` and ``vec`` in the folder."""
    (folder / "run.cjs").write_text(NODE)
    subprocess.run(["node", f"--max-old-space-size={memory_mb}", str(folder / "run.cjs"), str(code.resolve()), str(folder), str(dims), str(most)], check=True)
    of, found = (folder / "of").read_bytes(), json.loads((folder / "rest.json").read_text())
    if len(found["sizes"]) > 255:
        raise SystemExit(f"{len(found['sizes'])} groups without links to each other: too many for one byte")
    return of, found


def write_groups(out: Path, base: int, of: bytes, found: dict) -> None:
    """``groups.u8.gz`` and ``index.json``; ``of`` and ``found["typical"]`` count molecules by rank, from 0."""
    (out / "groups.u8.gz").write_bytes(gzip.compress(of, mtime=0))
    (out / "index.json").write_text(json.dumps({
        "format": FORMAT,
        "base": base,
        "count": len(of),
        "path": "groups.u8.gz",
        "groups": [
            {"size": size, "rank": base + typical, "similar": similar}
            for size, typical, similar in zip(found["sizes"], found["typical"], found["similar"])
        ],
    }, separators=(",", ":")))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map", type=Path, help="map folder with vectors/ next to ranked/ or shuffled/")
    ap.add_argument("--most", type=int, default=40, help="most groups, at most 255; the viewer has 40 colours")
    ap.add_argument("--jobs", type=int, default=5, help="threads for the neighbour search")
    args = ap.parse_args(argv)
    if not 1 <= args.most <= 255:
        raise SystemExit("--most must be between 1 and 255")
    start = time.time()

    def done(what: str) -> None:
        print(f"{what} ({time.time() - start:.0f}s)", flush=True)

    trees = [args.map / "vectors" / o for o in ORDERS if (args.map / "vectors" / o / "index.json").exists()]
    if not trees:
        raise SystemExit(f"no vector files in {args.map}: run scripts.build_vector_tiles first")
    vec, rank, index = read_tree(trees[0])
    if index["count"] != index.get("total", index["count"]):
        raise SystemExit("the vector files hold only the first rows of this map")
    base = int(rank.min())
    if not np.array_equal(np.sort(rank), np.arange(base, base + len(rank))):
        raise SystemExit("the ranks of the map have gaps")
    vec = vec[np.argsort(rank)]
    done(f"{len(vec):,} molecules, {index['dims']} numbers each")

    with tempfile.TemporaryDirectory() as tmp:
        neighbours(vec, args.jobs).tofile(f"{tmp}/near")
        vec.tofile(f"{tmp}/vec")
        del vec, rank  # the next step needs the memory
        done("neighbours found")
        code = Path(tmp) / "groups.cjs"
        bundle(code)
        of, found = run_groups(Path(tmp), code, index["dims"], args.most)
    done(f"{len(found['sizes'])} groups of {min(found['sizes']):,} to {max(found['sizes']):,} molecules")

    out, partial = args.map / "groups", args.map / "groups.partial"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir()
    write_groups(partial, base, of, found)
    if out.exists():
        shutil.rmtree(out)
    partial.rename(out)
    for order in ORDERS:
        manifest = args.map / order / "manifest.json"
        if manifest.exists():
            content = json.loads(manifest.read_text())
            content["group_store"] = "../groups/index.json"
            manifest.write_text(json.dumps(content, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
