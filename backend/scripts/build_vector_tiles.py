"""Write small vector files for the viewer's "Show similar groups" feature.

The viewer groups the molecules on screen by their high-dimensional vectors. Shipping
full embeddings is too much (768 x float16 = 1.5 kB per molecule), and the Deepscatter
tiles hold up to 50,000 rows each, so one close-up would pull many megabytes. This
script writes separate, finer trees that are cheap to read for any view.

The vectors come from what the map has:

* ``embeddings/`` (MoLFormer maps): reduced to ``--dims`` numbers with PCA and stored
  as int8, with one scale for all numbers, so squared differences are plain integers.
  On 48 views, 256 numbers kept 96 % of the 15 nearest neighbours and gave groups as
  close to those of the full embeddings as Leiden's own variation allows; 64 kept 77 %
  and changed the groups;
* otherwise MACCS fingerprints, computed from ``smiles/``: 166 yes/no keys, one bit
  each. The number of keys that differ is the squared Euclidean distance the thesis
  maps were laid out with. On 24 views of ZINC 250k, Tanimoto gave practically the
  same neighbours (24.8 % shared with ECFP4 instead of 24.9 %).

Each load order of the map (``ranked``, ``shuffled``) gets its own tree. A node keeps
the first ``--cap`` rows of its area in that order and passes the rest on to two children,
halved by the median along the longer side. The map draws molecules in the same order up
to some row, so the viewer finds exactly the dots it shows by reading a view's nodes
top-down until that row. A file also holds molecules that are not drawn: on the whole of
ZINC 250k (MoLFormer) 1.3 to 1.6 times as many are read as are drawn. The quadtree with 1000
per file that was used before (``vtile-v1``, still readable) took about 2.3 times as many;
in close-ups the two are nearly the same.

Each row carries its own position and rank, so the browser needs nothing from
the map tiles: ``rank`` is the key of the SMILES store.

Files (``vectors/<order>/<number>.vt.gz``), before gzip, little-endian::

    b"VTL1" | u32 n | u32 dims | ix u32[n] | rank u32[n] | x f32[n] | y f32[n] |
    int8[dims][n]           (``bits`` 8: all first numbers, then all second numbers, ...)
    u8[dims][ceil(n / 8)]   (``bits`` 1: the same, eight molecules per byte, lowest bit first)

``ix`` is the row in the load order and ascends within a file.
``vectors/<order>/index.json`` lists every file as ``[n, first_ix, x0, y0, x1, y1]``, with
the box its molecules are in. The tile manifests get a ``vector_store`` entry that points to it.

Needs a compact map (``ctile-v1``) with ``embeddings/`` or ``smiles/``. Fingerprints take
about 2.5 ms per molecule and core: a minute for ZINC 250k, 10 for ChEMBL, 5 core hours
for PubChem (use benchmark/slurm/vectors.slurm). ``--rows`` covers only the first rows of
the ranked order: all dots of views that need no more rows, and the highest-ranked dots of
closer views. Run from ``backend/``:

    python -m scripts.build_vector_tiles ../data/maps/chembl_mf/app
    python -m scripts.build_vector_tiles ../frontend/public/deepscatter/zinc250k
    python -m scripts.build_vector_tiles ../frontend/public/deepscatter/pubchem9m --rows 1000000
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

FORMAT = "vtile-v2"
MAGIC = b"VTL1"
Q16_MAX = 65535
ORDERS = ("ranked", "shuffled")
MACCS_KEYS = 166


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


def load_order(order_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Positions (n x 2) and ranks, both in load order."""
    tiles = [read_compact_tile(f) for f in sorted(order_dir.rglob("*.ctile.gz"))]
    if not tiles:
        raise SystemExit(f"no compact tiles in {order_dir}")
    ix = np.concatenate([t["ix"] for t in tiles]).astype(np.int64)
    n = len(ix)
    if not np.array_equal(np.sort(ix), np.arange(n)):
        raise SystemExit(f"{order_dir}: tiles do not hold each row exactly once")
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


def _maccs_chunk(path: Path, smiles_field: int) -> np.ndarray:
    """Packed MACCS keys of one SMILES chunk; molecules RDKit cannot read get no keys."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    lines = gzip.decompress(path.read_bytes()).decode().rstrip("\n").split("\n")
    keys = np.zeros((len(lines), MACCS_KEYS + 1), np.uint8)
    for i, line in enumerate(lines):
        mol = Chem.MolFromSmiles(line.split("\t")[smiles_field])
        if mol is not None:
            DataStructs.ConvertToNumpyArray(rdMolDescriptors.GetMACCSKeysFingerprint(mol), keys[i])
    return np.packbits(keys[:, 1:], axis=1, bitorder="little")  # RDKit's key 0 is unused


def fingerprints(root: Path, workers: int, last_rank: int) -> tuple[np.ndarray, int]:
    """Packed MACCS keys of the molecules up to ``last_rank`` in rank order, and the first rank."""
    index = json.loads((root / "index.json").read_text())
    if index["key"] != "rank":
        raise SystemExit("SMILES store must be keyed by rank")
    paths = [root / index["path"].replace("{chunk}", str(c)) for c in range(index["chunks"])]
    count = last_rank - index["base"] + 1
    paths = paths[: -(-count // index["chunk_size"])]
    field = index.get("fields", ["smiles"]).index("smiles")
    done, start = [], time.time()
    with ProcessPoolExecutor(workers) as pool:
        for keys in pool.map(_maccs_chunk, paths, [field] * len(paths)):
            done.append(keys)
            if len(done) % 100 == 0:
                print(f"  {len(done):,} of {len(paths):,} chunks ({time.time() - start:.0f}s)", flush=True)
    keys = np.concatenate(done)[:count]
    if len(keys) != count:
        raise SystemExit(f"SMILES store holds {len(keys):,} molecules, not {count:,}")
    return keys, index["base"]


def build_tree(xy: np.ndarray, cap: int) -> list[np.ndarray]:
    """The rows of each node, ascending; the first node holds the first rows of the map."""
    nodes, stack = [], [np.arange(len(xy))]
    while stack:
        rows = stack.pop()
        nodes.append(rows[:cap])
        rest = rows[cap:]
        if len(rest) <= cap:
            if len(rest):
                nodes.append(rest)
            continue
        places = xy[rest]
        along = places[:, np.argmax(np.ptp(places, axis=0))]
        half = np.zeros(len(rest), bool)
        half[np.argpartition(along, len(rest) // 2)[: len(rest) // 2]] = True
        stack += [rest[~half], rest[half]]
    return nodes


def outer_box(places: np.ndarray) -> list[float]:
    """x0, y0, x1, y1 around all places, in few digits."""
    margin = 5e-6
    lo, hi = places.min(0).astype(np.float64) - margin, places.max(0).astype(np.float64) + margin
    return [round(float(v), 5) for v in (*lo, *hi)]


def encode_file(rows: np.ndarray, xy: np.ndarray, rank: np.ndarray, vec: np.ndarray, dims: int, bits: int) -> bytes:
    if bits == 1:
        columns = np.packbits(np.unpackbits(vec, axis=1, count=dims, bitorder="little").T, axis=1, bitorder="little")
    else:
        columns = vec.T
    return gzip.compress(
        MAGIC
        + struct.pack("<II", len(rows), dims)
        + rows.astype("<u4").tobytes()
        + rank.astype("<u4").tobytes()
        + xy[:, 0].astype("<f4").tobytes()
        + xy[:, 1].astype("<f4").tobytes()
        + columns.tobytes(),
        compresslevel=6,
        mtime=0,
    )


def read_tree(root: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Vectors (int8; 0 or 1 for fingerprints) and ranks of all molecules in the files, in load order, and the index."""
    index = json.loads((root / "index.json").read_text())
    n, dims, bits = index["count"], index["dims"], index["bits"]
    rank, vec = np.empty(n, np.int64), np.empty((n, dims), np.int8)

    if index["format"] == FORMAT:
        files = [f"{f}.vt.gz" for f in range(len(index["nodes"]))]
    else:
        files = [f"{z}/{x}/{y}.vt.gz" for z, x, y, _, _ in index["nodes"]]

    def read(file: str) -> None:
        raw = gzip.decompress((root / file).read_bytes())
        m = struct.unpack_from("<I", raw, 4)[0]
        ix = np.frombuffer(raw, "<u4", m, 12)
        rank[ix] = np.frombuffer(raw, "<u4", m, 12 + 4 * m)
        columns = np.frombuffer(raw, np.uint8, offset=12 + 16 * m).reshape(dims, -1)
        if bits == 1:
            columns = np.unpackbits(columns, axis=1, count=m, bitorder="little")
        vec[ix] = columns.T.astype(np.int8)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(read, files))
    return vec, rank, index


def write_tree(
    out: Path, order: str, total: int, xy: np.ndarray, rank: np.ndarray, vec: np.ndarray, info: dict, cap: int
) -> str:
    """Write the tree of one load order; ``vec`` holds the vectors in that order. Returns a summary."""
    nodes = build_tree(xy, cap)
    out.mkdir(parents=True)

    def write(file: int) -> int:
        rows = nodes[file]
        data = encode_file(rows, xy[rows], rank[rows], vec[rows], info["dims"], info["bits"])
        (out / f"{file}.vt.gz").write_bytes(data)
        return len(data)

    with ThreadPoolExecutor(4) as pool:
        size = sum(pool.map(write, range(len(nodes))))
    index = {
        "format": FORMAT,
        "order": order,
        "count": len(xy),
        "total": total,  # molecules on the map; more than count with --rows
        **info,
        "path": "{file}.vt.gz",
        "nodes": [[len(rows), int(rows[0]), *outer_box(xy[rows])] for rows in nodes],
    }
    (out / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    return f"{order}: {len(nodes):,} files, {size / 1e6:.0f} MB"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map", type=Path, help="map folder with ranked/ or shuffled/, and embeddings/ or smiles/")
    ap.add_argument("--dims", type=int, default=256, help="numbers kept of an embedding")
    ap.add_argument("--cap", type=int, default=500, help="molecules per file")
    ap.add_argument("--rows", type=int, help="only the first rows of the ranked order (of the only order, without ranked/)")
    ap.add_argument("--sample-chunks", type=int, default=24, help="embedding chunks used to fit the PCA")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="processes for fingerprints")
    args = ap.parse_args(argv)
    start = time.time()

    orders = {o: load_order(args.map / o) for o in ORDERS if (args.map / o / "manifest.json").exists()}
    if not orders:
        raise SystemExit(f"no ranked/ or shuffled/ tiles in {args.map}")
    total = len(next(iter(orders.values()))[1])
    if args.rows and args.rows < total:
        order = "ranked" if "ranked" in orders else "shuffled"
        xy, rank = orders[order]
        orders = {order: (xy[: args.rows], rank[: args.rows])}
    if (args.map / "embeddings").exists():
        emb = Embeddings(args.map / "embeddings")
        codes, kept = encode_vectors(emb, args.dims, args.sample_chunks)
        base = emb.index["base"]
        info = {"vectors": "pca", "bits": 8, "dims": args.dims, "variance_kept": round(kept, 4)}
        print(f"{len(codes):,} molecules, {args.dims} numbers keep {kept:.0%} of the variance ({time.time() - start:.0f}s)")
    else:
        last_rank = max(int(rank.max()) for _, rank in orders.values())
        codes, base = fingerprints(args.map / "smiles", args.workers, last_rank)
        info = {"vectors": "maccs", "bits": 1, "dims": MACCS_KEYS}
        empty = int((~codes.any(axis=1)).sum())
        print(f"{len(codes):,} fingerprints, {empty:,} of them empty ({time.time() - start:.0f}s)")

    out, tmp = args.map / "vectors", args.map / "vectors.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    for order, (xy, rank) in orders.items():
        row = rank - base
        if (len(row) != len(codes) and not args.rows) or row.min() < 0 or row.max() >= len(codes):
            raise SystemExit(f"{order}/ and the vectors do not hold the same molecules")
        print(write_tree(tmp / order, order, total, xy, rank, codes[row], info, args.cap), f"({time.time() - start:.0f}s)", flush=True)
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    # Tell the viewer where to find them, as compact_deepscatter_tiles.py does for the SMILES store.
    for order in orders:
        manifest = args.map / order / "manifest.json"
        content = json.loads(manifest.read_text())
        content["vector_store"] = f"../vectors/{order}/index.json"
        manifest.write_text(json.dumps(content, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
