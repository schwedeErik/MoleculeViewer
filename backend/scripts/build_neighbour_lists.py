"""Write the most similar molecules of every molecule, for the viewer's "Show similar groups" feature.

To group the molecules on screen, the viewer needs to know which of them are similar. It can
work that out from their vectors (see build_vector_tiles.py), but these are about five times the
download of the finished lists, which this script prepares. With them the groups are on screen
first, and the vectors, which the viewer needs for everything else, follow.

The nearest molecules of the whole map are of no use when only some of them are drawn: with
20,000 of ZINC's 250,000 dots, about one of 15 is on screen. So there are lists for several
densities: for all molecules, for the first half of the load order, the first quarter, and so
on. The viewer takes the smallest one that has all dots it draws, so that at least half of
them are on screen, as far as they are inside the view.

Kept small, about 37 bytes per molecule and density with its place and rank (ZINC 250k, 30
neighbours each):

* Molecules are numbered by their place on the map, one file after another. Similar ones are
  often close there, so the differences between their numbers are small.
* If A is among the nearest of B or B among those of A, the pair is stored once. Which of the
  two it was, and how close they are, is lost. On six views of ZINC 250k, groups found from the
  bare pairs were as good as from the sorted lists (modularity within 0.004).

Files (``near/<order>/<rows>/<number>.nt.gz``) for the first ``rows`` rows of the load order,
before gzip, little-endian::

    b"NTL1" | u32 n | u32 pairs | f32 x0, y0, x1, y1 |
    u16 x[n] | u16 y[n]     (within the box, as 0 to 65535; all low bytes, then all high bytes)
    u32 rank[n]             (all lowest bytes first, and so on)
    u16 count[n]            (pairs stored with this molecule; low bytes, then high bytes)
    varint ix[n]            (row of the load order, ascending: the difference to the one before)
    varint to[pairs]        (number of the other molecule, higher than its own and ascending:
                             the difference to its own, then to the one before)

A varint has seven bits per byte, lowest first; the top bit says that more follow. Every file
holds ``PER_FILE`` molecules, except the last: molecule ``i`` of file ``f`` has the number
``PER_FILE * f + i``. ``near/<order>/index.json`` gives for every density the box of each file.
The tile manifests get a ``neighbour_store`` entry that points to it.

Needs the vector files; run it again whenever these are written anew. Tested only on ZINC 250k
(MoLFormer), where it takes about 2.5 minutes for both load orders; run larger maps on the cluster. Run from ``backend/``:

    python -m scripts.build_neighbour_lists ../data/maps/zinc250k_mf/app
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts.build_vector_tiles import ORDERS, load_order, outer_box, read_tree

FORMAT = "near-v1"
MAGIC = b"NTL1"
PER_FILE = 1024
# The viewer compares smaller views in full, so it needs no lists for them (EXACT in neighbours.ts).
SMALLEST = 4000


def nearest(vec: np.ndarray, k: int, jobs: int) -> np.ndarray:
    """The ``k`` nearest of each molecule by Euclidean distance; finds nearly all of them."""
    from pynndescent import NNDescent

    index = NNDescent(vec.astype(np.float32), n_neighbors=k + 1, n_jobs=jobs, random_state=1).neighbor_graph[0]
    others = index != np.arange(len(vec))[:, None]
    others[others.all(1), -1] = False  # not even found itself: drop the farthest
    return index[others].reshape(-1, k)


def areas(xy: np.ndarray) -> list[np.ndarray]:
    """Rows in compact areas with ``PER_FILE`` each, neighbouring areas one after another; ascending in each."""
    out, stack = [], [np.arange(len(xy))]
    while stack:
        rows = stack.pop()
        files = -(-len(rows) // PER_FILE)
        if files == 1:
            out.append(np.sort(rows))
            continue
        left = files // 2 * PER_FILE
        places = xy[rows]
        order = np.argpartition(places[:, np.argmax(np.ptp(places, axis=0))], left - 1)
        stack += [rows[order[left:]], rows[order[:left]]]
    return out


def varints(values: np.ndarray) -> bytes:
    values = values.astype(np.uint32)
    parts = np.stack([(values >> (7 * b)) & 127 for b in range(5)], axis=1).astype(np.uint8)
    more = np.stack([values >= (1 << (7 * (b + 1))) if b < 4 else np.zeros(len(values), bool) for b in range(5)], axis=1)
    kept = np.hstack([np.ones((len(values), 1), bool), more[:, :4]])
    return (parts | (more.astype(np.uint8) << 7))[kept].tobytes()


def planes(values: np.ndarray, dtype: str) -> bytes:
    raw = np.ascontiguousarray(values.astype(dtype))
    return raw.view(np.uint8).reshape(len(values), raw.itemsize).T.tobytes()


def write_density(out: Path, xy: np.ndarray, rank: np.ndarray, near: np.ndarray) -> tuple[dict, int]:
    """Write the lists of one density; returns its entry in the index and the size of its files."""
    n, k = near.shape
    files = areas(xy)
    order = np.concatenate(files)
    number = np.empty(n, np.int64)
    number[order] = np.arange(n)
    one, other = np.repeat(number, k), number[near.ravel()]
    pairs = np.unique(np.minimum(one, other) * n + np.maximum(one, other))
    one, other = pairs // n, pairs % n
    count = np.bincount(one, minlength=n)
    first = np.concatenate([[0], np.cumsum(count)])
    steps = np.diff(other, prepend=0)
    starts = first[:-1][count > 0]
    steps[starts] = other[starts] - one[starts]
    out.mkdir(parents=True)

    def write(f: int) -> int:
        rows = files[f]
        at = f * PER_FILE
        a, b = first[at], first[at + len(rows)]
        places = xy[rows].astype(np.float64)
        lo, hi = places.min(0).astype(np.float32), places.max(0).astype(np.float32)
        size = np.maximum(hi.astype(np.float64) - lo, 1e-12)
        q = np.clip(np.round((places - lo) / size * 65535), 0, 65535)
        data = gzip.compress(
            MAGIC
            + struct.pack("<II4f", len(rows), b - a, *lo, *hi)
            + planes(q[:, 0], "<u2")
            + planes(q[:, 1], "<u2")
            + planes(rank[rows], "<u4")
            + planes(count[at : at + len(rows)], "<u2")
            + varints(np.diff(rows, prepend=0))
            + varints(steps[a:b]),
            compresslevel=9,
            mtime=0,
        )
        (out / f"{f}.nt.gz").write_bytes(data)
        return len(data)

    with ThreadPoolExecutor(4) as pool:
        size = sum(pool.map(write, range(len(files))))
    return {"rows": n, "boxes": [outer_box(xy[rows]) for rows in files]}, size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map", type=Path, help="map folder with vectors/ (see build_vector_tiles.py)")
    ap.add_argument("--neighbours", type=int, default=30, help="nearest molecules looked up for each one")
    ap.add_argument("--jobs", type=int, default=4, help="processors to use")
    args = ap.parse_args(argv)
    start = time.time()

    orders = [o for o in ORDERS if (args.map / "vectors" / o / "index.json").exists()]
    if not orders:
        raise SystemExit(f"no vector files in {args.map}")
    out, tmp = args.map / "near", args.map / "near.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    for order in orders:
        vec, vec_rank, index = read_tree(args.map / "vectors" / order)
        xy, rank = load_order(args.map / order)
        n = index["count"]
        if index.get("total", n) != n or not np.array_equal(vec_rank, rank):
            raise SystemExit(f"{order}/ and its vectors do not hold the same molecules")
        densities, total, rows = [], 0, n
        while rows > max(SMALLEST, args.neighbours + 1):
            near = nearest(vec[:rows], args.neighbours, args.jobs)
            density, size = write_density(tmp / order / str(rows), xy[:rows], rank[:rows], near)
            densities.append(density)
            total += size
            print(f"{order}, first {rows:,}: {size / rows:.0f} bytes per molecule ({time.time() - start:.0f}s)", flush=True)
            rows //= 2
        if not densities:
            raise SystemExit(f"{order}: too few molecules to need lists")
        content = {
            "format": FORMAT,
            "order": order,
            "count": n,
            "per_file": PER_FILE,
            "neighbours": args.neighbours,
            "path": "{rows}/{file}.nt.gz",
            "densities": densities[::-1],  # sparsest first
        }
        (tmp / order / "index.json").write_text(json.dumps(content, separators=(",", ":")))
        print(f"{order}: {sum(len(d['boxes']) for d in densities):,} files, {total / 1e6:.1f} MB", flush=True)
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    for order in orders:
        manifest = args.map / order / "manifest.json"
        content = json.loads(manifest.read_text())
        content["neighbour_store"] = f"../near/{order}/index.json"
        manifest.write_text(json.dumps(content, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
