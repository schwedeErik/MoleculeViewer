"""Build the point sample the explainer page draws.

The page shows real molecules, not an illustration: real map coordinates and the
real deployed rank, so "ranked order" on the page is the order the app uses.

Points come from the published map tiles, so any dataset the site serves can be
used — including PubChem, which has no row in the local database. The tiles keep
x, y and rank, which is everything the page draws.

    python -m scripts.build_explainer_data                      # PubChem
    python -m scripts.build_explainer_data --dataset zinc250k

The page compares two selections, so the file holds two real arrays:

  ranked  the genuine first N molecules by rank — what the map draws first
  random  a uniform random sample of the whole dataset — the honest baseline

Thinning one array by rank and calling its prefix "ranked" would compare neither
faithfully, so both are shipped.

Writes to frontend/public/explainer/:
  <slug>-sample.bin   Int16 x, y interleaved: the ranked array, then the random one
  <slug>-sample.json  counts, bounds and a few example molecules for the structure scene
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
from pathlib import Path

import numpy as np

SAMPLE = 50_000  # points per array (~200 KB raw each, less over the wire)
EXAMPLES = 6  # molecules drawn as structures
MAGIC = b"CTL1"
Q16_MAX = 65535


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def tiles_dir(slug: str) -> Path:
    return repo_root() / "frontend" / "public" / "deepscatter" / slug / "ranked"


def _unshuffle(buf: bytes, offset: int, n: int, width: int, dtype) -> np.ndarray:
    """Undo the byte shuffle written by compact_deepscatter_tiles.py."""
    planes = np.frombuffer(buf, dtype=np.uint8, count=n * width, offset=offset).reshape(width, n)
    return np.ascontiguousarray(planes.T).view(dtype).reshape(n)


def decode_tile(raw: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode one ``ctile-v1`` tile into (x, y, rank)."""
    if raw[:4] != MAGIC:
        raise ValueError("not a compact tile")
    header_len = struct.unpack_from("<I", raw, 4)[0]
    header = json.loads(raw[8 : 8 + header_len].decode())
    n = header["n"]
    offset = 8 + header_len
    offset += -offset % 4

    out: dict[str, np.ndarray] = {}
    for col in header["columns"]:
        enc, name = col["enc"], col["name"]
        if enc == "f32":
            out[name] = _unshuffle(raw, offset, n, 4, np.float32).astype(np.float64)
            offset += n * 4
        elif enc == "q16":
            q = _unshuffle(raw, offset, n, 2, np.uint16).astype(np.float64)
            lo, hi = col["min"], col["max"]
            out[name] = lo + q * ((hi - lo) / Q16_MAX)
            offset += n * 2
        elif enc == "delta-u32":
            out[name] = np.cumsum(_unshuffle(raw, offset, n, 4, np.uint32), dtype=np.uint64)
            offset += n * 4
        elif enc == "u32":
            out[name] = _unshuffle(raw, offset, n, 4, np.uint32).astype(np.uint64)
            offset += n * 4
        elif enc == "ix+1":
            out[name] = out["ix"] + 1
        else:
            raise ValueError(f"unknown encoding {enc!r}")
    return out["x"], out["y"], out["rank"]


def load_tiles(slug: str) -> tuple[np.ndarray, np.ndarray]:
    """Every point of a dataset's ranked tiles, as (xy, rank)."""
    files = sorted(tiles_dir(slug).rglob("*.ctile.gz"))
    if not files:
        raise SystemExit(f"no tiles in {tiles_dir(slug)}; build them first")
    xs, ys, ranks = [], [], []
    for i, f in enumerate(files):
        x, y, rank = decode_tile(gzip.decompress(f.read_bytes()))
        xs.append(x)
        ys.append(y)
        ranks.append(rank)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)} tiles", flush=True)
    xy = np.stack([np.concatenate(xs), np.concatenate(ys)], axis=1)
    return xy, np.concatenate(ranks)


def example_smiles(slug: str, count: int) -> list[str]:
    """A few SMILES for the structure scene, from the dataset's own SMILES store."""
    store = tiles_dir(slug).parent / "smiles"
    out: list[str] = []
    for chunk in sorted(store.glob("*.txt.gz"))[:1]:
        text = gzip.decompress(chunk.read_bytes()).decode()
        for line in text.splitlines():
            smi = line.split("\t")[-1].strip()
            # Skip the very small and the very large: both draw badly at thumbnail size.
            if 20 <= len(smi) <= 55:
                out.append(smi)
            if len(out) >= count * 12:
                break
    step = max(1, len(out) // max(1, count))
    return out[::step][:count]


def select(xy: np.ndarray, rank: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The sample's frame and its two picks, as indices into the tiles: the top `n` by rank and a seeded random `n`.

    Shared with build_explainer_space.py, which needs the same random pick (the
    page's point cloud) to know which molecule each point is.
    """
    # One shared frame for both arrays, from the full dataset, with the outlier
    # tail left out so the map is not squashed into a dot. Outliers are dropped,
    # not clamped: clamping piles them up along the frame as a visible border.
    lo = np.percentile(xy, 0.2, axis=0)
    hi = np.percentile(xy, 99.8, axis=0)
    inside = np.all((xy >= lo) & (xy <= hi), axis=1)
    candidates = np.flatnonzero(inside)

    by_rank = candidates[np.argsort(rank[candidates], kind="stable")]
    ranked = by_rank[:n]  # the real top n inside the frame: what the map draws first
    n = min(n, len(candidates))
    random_pick = np.sort(np.random.default_rng(0).choice(candidates, size=n, replace=False))
    return lo, hi, ranked, random_pick


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="pubchem9m")
    ap.add_argument("--sample", type=int, default=SAMPLE)
    args = ap.parse_args()

    manifest = json.loads((tiles_dir(args.dataset) / "manifest.json").read_text())
    print(f"decoding {args.dataset} tiles ({manifest['count']:,} molecules)…", flush=True)
    xy, rank = load_tiles(args.dataset)
    n_total = len(xy)
    n = min(args.sample, n_total)

    lo, hi, ranked, random_pick = select(xy, rank, n)
    n = len(random_pick)

    def quantize(idx: np.ndarray) -> np.ndarray:
        norm = (xy[idx] - lo) / (hi - lo)
        return np.rint(norm * 32000).astype(np.int16)

    out = repo_root() / "frontend" / "public" / "explainer"
    out.mkdir(parents=True, exist_ok=True)
    bin_path = out / f"{args.dataset}-sample.bin"
    bin_path.write_bytes(quantize(ranked).tobytes() + quantize(random_pick).tobytes())

    meta = {
        "dataset": args.dataset,
        "molecules_total": int(manifest["count"]),
        "points": int(n),
        "scale": 32000,
        "bounds": {"min_x": float(lo[0]), "min_y": float(lo[1]), "max_x": float(hi[0]), "max_y": float(hi[1])},
        "examples": example_smiles(args.dataset, EXAMPLES),
    }
    (out / f"{args.dataset}-sample.json").write_text(json.dumps(meta, indent=2))
    print(f"{n:,} ranked + {n:,} random of {n_total:,} -> {bin_path} ({bin_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
