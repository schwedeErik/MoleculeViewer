"""Convert a Deepscatter tile tree to compact, gzipped tiles plus a SMILES store.

Takes an existing quadfeather tile tree (one dataset, with ``ranked/`` and/or
``shuffled/``) and writes a copy that downloads far less:

Tiles (``<order>/<z>/<x>/<y>.ctile.gz``) keep only what the map draws:

* ``x`` / ``y`` as 16-bit integers spread over the tile's own bounding box
  (``q16``). A tile keeps 32-bit floats instead when it is shallower than
  ``--f32-depth`` (its points are drawn at every zoom, so they must stay exact
  when zoomed in) or when 16 bits would be off by more than
  ``--max-error-frac`` of the dataset's core width (tiles stretched by
  far-away outliers).
* ``ix`` (Deepscatter's row index) as differences to the previous row.
* ``rank`` is left out when it equals ``ix + 1`` (always true for ranked
  order) and rebuilt in the browser; otherwise stored as uint32.
* ``id`` and ``smiles`` move to the SMILES store.

Every array is byte-shuffled (all first bytes, then all second bytes, ...)
before the whole file is gzipped; that groups similar bytes and roughly
halves the gzip output for this data.

File layout before gzip (little-endian)::

    b"CTL1" | u32 header length | header JSON (utf-8) | pad to 4 bytes |
    one byte-shuffled section per stored column, in header order

The browser decodes it back into a normal Arrow tile
(``frontend/src/compactTiles.ts``), so Deepscatter sees ordinary tiles.

SMILES store (``smiles/<n>.txt.gz`` + ``smiles/index.json``): gzip text,
one ``id<TAB>smiles`` line per molecule, ordered by ``rank``. The molecule
with rank ``k`` is line ``(k - base) % chunk_size`` of chunk
``(k - base) // chunk_size``. Shared by all orders.

Run from ``backend/``:

    python -m scripts.compact_deepscatter_tiles \\
        ../frontend/public/deepscatter/zinc250k \\
        ../frontend/public/deepscatter/zinc250k-compact
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

FORMAT = "ctile-v1"
MAGIC = b"CTL1"
Q16_MAX = 65535
UINT32_MAX = 2**32 - 1


def tile_files(order_dir: Path) -> list[Path]:
    return sorted(p for p in order_dir.rglob("*.feather") if p.name != "manifest.feather")


def shuffle_bytes(a: np.ndarray) -> bytes:
    """All first bytes, then all second bytes, ... (little-endian)."""
    a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<")))
    return np.ascontiguousarray(a.view(np.uint8).reshape(-1, a.itemsize).T).tobytes()


def as_uint32(values: np.ndarray, name: str) -> np.ndarray:
    if len(values) and (
        not np.all(np.isfinite(values))
        or np.any(values != np.round(values))
        or values.min() < 0
        or values.max() > UINT32_MAX
    ):
        raise ValueError(f"column {name!r} is not a non-negative integer below 2**32")
    return values.astype(np.uint32)


def quantize(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    if span <= 0:
        return np.zeros(len(values), np.uint16), lo, hi
    q = np.round((values - lo) / span * Q16_MAX)
    return np.clip(q, 0, Q16_MAX).astype(np.uint16), lo, hi


def core_width(order_dir: Path) -> float:
    """Width of the central 98% of points (p1..p99), the larger of x and y."""
    xs, ys = [], []
    for f in tile_files(order_dir):
        t = feather.read_table(f, columns=["x", "y"])
        xs.append(np.asarray(t["x"]))
        ys.append(np.asarray(t["y"]))
    if not xs:
        return 0.0
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float(max(np.ptp(np.percentile(x, [1, 99])), np.ptp(np.percentile(y, [1, 99]))))


def encode_tile(table, depth: int, f32_depth: int, max_error: float) -> tuple[bytes, float, bool]:
    """Return (gzipped compact tile, largest coordinate error, stored as float32)."""
    n = table.num_rows
    columns: list[dict] = []
    sections: list[bytes] = []
    max_err = 0.0

    def q16_error(name: str) -> float:
        values = np.asarray(table[name], dtype=np.float64)
        return float(np.ptp(values)) / Q16_MAX / 2 if n else 0.0

    use_f32 = depth < f32_depth or n == 0 or max(q16_error("x"), q16_error("y")) > max_error
    for name in ("x", "y"):
        values = np.asarray(table[name], dtype=np.float64)
        if use_f32:
            f32 = values.astype(np.float32)
            columns.append({"name": name, "enc": "f32"})
            sections.append(shuffle_bytes(f32))
            if n:
                max_err = max(max_err, float(np.abs(f32.astype(np.float64) - values).max()))
        else:
            q, lo, hi = quantize(values)
            columns.append({"name": name, "enc": "q16", "min": lo, "max": hi})
            sections.append(shuffle_bytes(q))
            decoded = lo + q.astype(np.float64) * ((hi - lo) / Q16_MAX)
            max_err = max(max_err, float(np.abs(decoded - values).max()))

    ix = as_uint32(np.asarray(table["ix"], dtype=np.float64), "ix")
    delta = np.diff(ix, prepend=np.uint32(0)).astype(np.uint32)  # wraps mod 2**32
    columns.append({"name": "ix", "enc": "delta-u32"})
    sections.append(shuffle_bytes(delta))

    rank = as_uint32(np.asarray(table["rank"], dtype=np.float64), "rank")
    if np.array_equal(rank, ix.astype(np.uint64) + 1):
        columns.append({"name": "rank", "enc": "ix+1"})
    else:
        columns.append({"name": "rank", "enc": "u32"})
        sections.append(shuffle_bytes(rank))

    meta = {k.decode(): v.decode() for k, v in (table.schema.metadata or {}).items()}
    header = json.dumps({"format": FORMAT, "n": n, "columns": columns, "metadata": meta}).encode()
    out = bytearray(MAGIC + struct.pack("<I", len(header)) + header)
    out += b"\0" * (-len(out) % 4)
    for s in sections:
        out += s
    return gzip.compress(bytes(out), compresslevel=9, mtime=0), max_err, use_f32


def convert_order(
    src: Path, dst: Path, f32_depth: int, max_error_frac: float
) -> tuple[dict[int, tuple[int, str]], dict]:
    store: dict[int, tuple[int, str]] = {}
    width = core_width(src)
    max_error = width * max_error_frac
    stats = {"src": 0, "dst": 0, "tiles": 0, "max_err": 0.0, "f32_rows": 0, "rows": 0,
             "core_width": width, "max_error": max_error}
    for f in tile_files(src):
        rel = f.relative_to(src)
        depth = int(rel.parts[0])
        table = feather.read_table(f)
        if "smiles" in table.column_names:
            ranks = np.asarray(table["rank"]).astype(np.int64).tolist()
            ids = np.asarray(table["id"]).astype(np.int64).tolist()
            for k, i, s in zip(ranks, ids, table["smiles"].to_pylist()):
                store[k] = (i, (s or "").strip())
        data, err, as_f32 = encode_tile(table, depth, f32_depth, max_error)
        target = dst / rel.with_suffix(".ctile.gz")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        stats["src"] += f.stat().st_size
        stats["dst"] += len(data)
        stats["tiles"] += 1
        stats["rows"] += table.num_rows
        stats["f32_rows"] += table.num_rows if as_f32 else 0
        stats["max_err"] = max(stats["max_err"], err)

    manifest_json = src / "manifest.json"
    if manifest_json.is_file():
        manifest = json.loads(manifest_json.read_text())
        slug = dst.parent.name
        manifest.update(
            slug=slug,
            columns=["x", "y", "ix", "rank"],
            include_smiles=False,
            tile_format=FORMAT,
            tile_suffix=".ctile.gz",
            f32_depth=f32_depth,
            max_error=max_error,
            smiles_store="../smiles/index.json",
        )
        if "source_url_path" in manifest:
            manifest["source_url_path"] = f"/deepscatter/{slug}/{dst.name}"
        (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return store, stats


def write_smiles_store(store: dict[int, tuple[int, str]], out: Path, chunk_size: int) -> tuple[int, int]:
    keys = np.fromiter(store.keys(), dtype=np.int64)
    base, top = int(keys.min()), int(keys.max())
    if len(keys) != top - base + 1:
        raise ValueError(
            f"ranks are not consecutive ({len(keys)} unique in {base}..{top}); "
            "the SMILES store needs one molecule per rank"
        )
    if any("\n" in s or "\t" in s for _, s in store.values()):
        raise ValueError("a SMILES string contains a tab or newline")

    out.mkdir(parents=True, exist_ok=True)
    count = len(keys)
    n_chunks = (count + chunk_size - 1) // chunk_size
    total = 0
    for c in range(n_chunks):
        lo = base + c * chunk_size
        hi = min(lo + chunk_size, top + 1)
        text = "\n".join(f"{store[k][0]}\t{store[k][1]}" for k in range(lo, hi)).encode()
        data = gzip.compress(text, compresslevel=9, mtime=0)
        (out / f"{c}.txt.gz").write_bytes(data)
        total += len(data)
    index = {
        "key": "rank",
        "base": base,
        "count": count,
        "chunk_size": chunk_size,
        "chunks": n_chunks,
        "path": "{chunk}.txt.gz",
        "fields": ["id", "smiles"],
        "format": "gzip text, one tab-separated line per molecule, ordered by key",
    }
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return total, n_chunks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("src", type=Path, help="dataset tile dir holding ranked/ and/or shuffled/")
    ap.add_argument("dst", type=Path, help="output dataset dir (replaced if it exists)")
    ap.add_argument("--chunk-size", type=int, default=2048, help="molecules per SMILES chunk")
    ap.add_argument(
        "--f32-depth",
        type=int,
        default=3,
        help="tiles shallower than this quadtree depth keep 32-bit coordinates (default 3)",
    )
    ap.add_argument(
        "--max-error-frac",
        type=float,
        default=2e-5,
        help="largest allowed 16-bit coordinate error, as a fraction of the core width "
        "(p1..p99) of the data; tiles above it keep float32 (default 2e-5)",
    )
    args = ap.parse_args(argv)

    orders = [d for d in ("ranked", "shuffled") if tile_files(args.src / d)]
    if not orders:
        print(f"no ranked/ or shuffled/ tile tree in {args.src}", file=sys.stderr)
        return 1
    if args.dst.exists():
        shutil.rmtree(args.dst)

    store: dict[int, tuple[int, str]] = {}
    for order in orders:
        found, s = convert_order(
            args.src / order, args.dst / order, args.f32_depth, args.max_error_frac
        )
        store = store or found
        print(
            f"{order}: {s['tiles']} tiles, {s['src'] / 1e6:.1f} MB -> {s['dst'] / 1e6:.1f} MB "
            f"({s['src'] / max(s['dst'], 1):.1f}x smaller); "
            f"{s['f32_rows']:,} of {s['rows']:,} points kept as float32; "
            f"max coordinate error {s['max_err']:.6f} "
            f"(limit {s['max_error']:.6f} = {args.max_error_frac:g} x core width {s['core_width']:.2f})"
        )
    if not store:
        print("source tiles have no smiles column; no SMILES store written")
        return 0
    total, n = write_smiles_store(store, args.dst / "smiles", args.chunk_size)
    print(
        f"smiles: {len(store):,} molecules in {n} chunks, {total / 1e6:.1f} MB "
        f"(avg {total / n / 1024:.0f} KB per chunk)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
