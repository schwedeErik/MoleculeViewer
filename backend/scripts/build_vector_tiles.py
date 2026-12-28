"""Write small vector files for the viewer's "Show similar groups" feature.

The viewer groups the molecules on screen by their high-dimensional vectors. Shipping the full embeddings is too much (768 x float16 = 1.5 kB per
molecule), and the Deepscatter tiles hold up to 50,000 rows each, so one
close-up would pull many megabytes. This script writes a separate, finer
quadtree that is cheap to read for any view:

* each vector is reduced to ``--dims`` numbers with PCA and stored as int8
  (one scale for all numbers, so squared differences are plain integers);
* molecules are taken in shuffled order. A node keeps the first ``--cap`` rows
  of its square and passes the rest on to its four children. Reading a view's
  nodes top-down therefore gives an unbiased random sample first, and every
  molecule once the leaves are reached.

Each row carries its own position and rank, so the browser needs nothing from
the map tiles: ``rank`` is the key of the SMILES store.

Files (``vectors/<z>/<x>/<y>.vt.gz``), before gzip, little-endian::

    b"VTL1" | u32 n | u32 dims | ix u32[n] | rank u32[n] | x f32[n] | y f32[n] |
    int8[dims][n]   (all first numbers, then all second numbers, ...)

``ix`` is the position in the shuffled order and ascends within a file.
``vectors/index.json`` lists every node as ``[z, x, y, n, first_ix]`` together
with the square the tree divides. The tile manifests get a ``vector_store`` entry
that points to it.

Needs a compact map (``ctile-v1``) with a shuffled order and its embedding
store. Run from ``backend/``:

    python -m scripts.build_vector_tiles ../data/maps/chembl_mf/app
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

FORMAT = "vtile-v1"
MAGIC = b"VTL1"
Q16_MAX = 65535
MAX_DEPTH = 24


def read_compact_tile(path: Path) -> dict[str, np.ndarray]:
    """Decode one ``ctile-v1`` file (see compact_deepscatter_tiles.py)."""
    raw = gzip.decompress(path.read_bytes())
    if raw[:4] != b"CTL1":
        raise ValueError(f"{path}: not a compact tile")
    header_len = struct.unpack_from("<I", raw, 4)[0]
    header = json.loads(raw[8 : 8 + header_len])
    n, offset = header["n"], 8 + header_len
    offset += -offset % 4
    out: dict[str, np.ndarray] = {}

    def section(width: int) -> bytes:
        nonlocal offset
        planes = np.frombuffer(raw, np.uint8, n * width, offset).reshape(width, n)
        offset += n * width
        return planes.T.tobytes()

    for col in header["columns"]:
        name, enc = col["name"], col["enc"]
        if enc == "f32":
            out[name] = np.frombuffer(section(4), "<f4")
        elif enc == "q16":
            q = np.frombuffer(section(2), "<u2").astype(np.float64)
            out[name] = (col["min"] + q * ((col["max"] - col["min"]) / Q16_MAX)).astype(np.float32)
        elif enc == "delta-u32":
            out[name] = np.cumsum(np.frombuffer(section(4), "<u4"), dtype=np.uint32)
        elif enc == "u32":
            out[name] = np.frombuffer(section(4), "<u4")
        elif enc == "ix+1":
            out[name] = out["ix"] + np.uint32(1)
        else:
            raise ValueError(f"{path}: unknown encoding {enc}")
    return out


def load_shuffled(order_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Positions (n x 2) and ranks, both in shuffled order."""
    tiles = [read_compact_tile(f) for f in sorted(order_dir.rglob("*.ctile.gz"))]
    if not tiles:
        raise SystemExit(f"no compact tiles in {order_dir}")
    ix = np.concatenate([t["ix"] for t in tiles]).astype(np.int64)
    n = len(ix)
    if not np.array_equal(np.sort(ix), np.arange(n)):
        raise SystemExit("shuffled tiles do not hold each row exactly once")
    xy, rank = np.empty((n, 2), np.float32), np.empty(n, np.int64)
    xy[ix, 0] = np.concatenate([t["x"] for t in tiles])
    xy[ix, 1] = np.concatenate([t["y"] for t in tiles])
    rank[ix] = np.concatenate([t["rank"] for t in tiles])
    return xy, rank


class Embeddings:
    """Chunked float16 store, keyed by rank; rows come back at unit length."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.index = json.loads((root / "index.json").read_text())
        if self.index["key"] != "rank" or self.index["dtype"] != "float16":
            raise SystemExit("embedding store must be float16, keyed by rank")

    def chunk(self, c: int) -> np.ndarray:
        path = self.root / self.index["path"].replace("{chunk}", str(c))
        e = np.fromfile(path, "<f2").reshape(-1, self.index["dim"]).astype(np.float32)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


def encode_vectors(emb: Embeddings, dims: int, sample_chunks: int) -> tuple[np.ndarray, float]:
    """All vectors as int8, in rank order, and the share of the variance they keep."""
    chunks = emb.index["chunks"]
    picked = np.unique(np.linspace(0, chunks - 1, min(sample_chunks, chunks)).astype(int))
    sample = np.concatenate([emb.chunk(int(c)) for c in picked])
    mean = sample.mean(0)
    values, axes = np.linalg.eigh(np.cov((sample - mean).T))
    axes = axes[:, ::-1][:, :dims].astype(np.float32)
    step = np.abs((sample - mean) @ axes).max() / 127
    codes = np.empty((emb.index["count"], dims), np.int8)
    size = emb.index["chunk_size"]

    def run(c: int) -> None:
        q = np.round((emb.chunk(c) - mean) @ axes / step)
        codes[c * size : c * size + len(q)] = np.clip(q, -127, 127)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, range(chunks)))
    return codes, float(values[::-1][:dims].sum() / values.sum())


def build_tree(xy: np.ndarray, cap: int):
    """Yield (z, x, y, rows) with rows ascending; the square covers all points."""
    lo = xy.min(0).astype(np.float64)
    side = float((xy.max(0).astype(np.float64) - lo).max()) * (1 + 1e-6) or 1.0
    unit = (xy - lo) / side
    stack = [(0, 0, 0, np.arange(len(xy)))]
    nodes = []
    while stack:
        z, tx, ty, rows = stack.pop()
        keep = len(rows) if z == MAX_DEPTH else cap
        nodes.append((z, tx, ty, rows[:keep]))
        rest = rows[keep:]
        if not len(rest):
            continue
        cell = np.floor(unit[rest] * 2 ** (z + 1)).astype(np.int64)
        for cx in (2 * tx, 2 * tx + 1):
            for cy in (2 * ty, 2 * ty + 1):
                child = rest[(cell[:, 0] == cx) & (cell[:, 1] == cy)]
                if len(child):
                    stack.append((z + 1, cx, cy, child))
    return nodes, lo, side


def encode_file(rows: np.ndarray, xy: np.ndarray, rank: np.ndarray, vec: np.ndarray) -> bytes:
    return gzip.compress(
        MAGIC
        + struct.pack("<II", len(rows), vec.shape[1])
        + rows.astype("<u4").tobytes()
        + rank.astype("<u4").tobytes()
        + xy[:, 0].astype("<f4").tobytes()
        + xy[:, 1].astype("<f4").tobytes()
        + vec.T.tobytes(),
        compresslevel=6,
        mtime=0,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map", type=Path, help="map folder with shuffled/, embeddings/ and smiles/")
    ap.add_argument("--dims", type=int, default=64)
    ap.add_argument("--cap", type=int, default=1000, help="molecules per file")
    ap.add_argument("--sample-chunks", type=int, default=24, help="embedding chunks used to fit the PCA")
    args = ap.parse_args(argv)
    start = time.time()

    xy, rank = load_shuffled(args.map / "shuffled")
    emb = Embeddings(args.map / "embeddings")
    row = rank - emb.index["base"]
    if len(row) != emb.index["count"] or row.min() < 0 or row.max() >= emb.index["count"]:
        raise SystemExit("map tiles and embedding store do not hold the same molecules")
    codes, kept = encode_vectors(emb, args.dims, args.sample_chunks)
    print(f"{len(xy):,} molecules, {args.dims} numbers keep {kept:.0%} of the variance ({time.time() - start:.0f}s)")

    nodes, lo, side = build_tree(xy, args.cap)
    out, tmp = args.map / "vectors", args.map / "vectors.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    for z, x in {(z, x) for z, x, _, _ in nodes}:
        (tmp / str(z) / str(x)).mkdir(parents=True, exist_ok=True)

    def write(node) -> int:
        z, x, y, rows = node
        data = encode_file(rows, xy[rows], rank[rows], codes[row[rows]])
        (tmp / str(z) / str(x) / f"{y}.vt.gz").write_bytes(data)
        return len(data)

    with ThreadPoolExecutor(4) as pool:
        total = sum(pool.map(write, nodes))
    index = {
        "format": FORMAT,
        "count": len(xy),
        "dims": args.dims,
        "path": "{z}/{x}/{y}.vt.gz",
        "origin": [float(lo[0]), float(lo[1])],
        "side": side,
        "variance_kept": round(kept, 4),
        "nodes": [[z, x, y, len(rows), int(rows[0])] for z, x, y, rows in nodes],
    }
    (tmp / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    # Tell the viewer where to find them, as compact_deepscatter_tiles.py does for the SMILES store.
    for order in ("ranked", "shuffled"):
        manifest = args.map / order / "manifest.json"
        if manifest.exists():
            content = json.loads(manifest.read_text())
            content["vector_store"] = "../vectors/index.json"
            manifest.write_text(json.dumps(content, indent=2) + "\n")
    print(f"{len(nodes):,} files, {total / 1e6:.0f} MB in {out} ({time.time() - start:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
