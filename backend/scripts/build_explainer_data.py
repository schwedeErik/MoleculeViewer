"""Build the point sample the explainer page draws.

The page shows real molecules, not an illustration: a uniform random sample of the
map that the site opens, each molecule with its place on that map and its group.

    python -m scripts.build_explainer_data                  # 1. this one
    python -m scripts.build_explainer_molecule --no-embed   # 2. aspirin's place on the map
    python -m scripts.build_explainer_space                 # 3. the 3D space
    python -m scripts.build_explainer_family                # 4. aspirin's group, grouped and arranged

The molecules embedded for the 3D space (data/explainer-cache/, see
build_explainer_space.py) are part of the sample. They were drawn at random too.

Writes to frontend/public/explainer/:
  <slug>-sample.bin   int16 x, y interleaved, then the group of each molecule (uint8)
  <slug>-sample.json  counts and the frame that the coordinates are in
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
from pathlib import Path

import numpy as np

DATASET = "pubchem9m_molformer"
SAMPLE = 50_000
#: int16 units per side of the frame; molecules of a group can be arranged beyond it.
SCALE = 20_000
MAGIC = b"CTL1"
Q16_MAX = 65535


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def public_dir() -> Path:
    return repo_root() / "frontend" / "public" / "explainer"


def map_dir(slug: str) -> Path:
    return repo_root() / "data" / "maps" / slug / "app"


def embedded_file(slug: str) -> Path:
    """Molecules with a MoLFormer embedding: their ranks and the embeddings."""
    return repo_root() / "data" / "explainer-cache" / f"{slug}-embedded.npz"


def _unshuffle(buf: bytes, offset: int, n: int, width: int, dtype) -> np.ndarray:
    """Undo the byte shuffle written by compact_deepscatter_tiles.py."""
    planes = np.frombuffer(buf, dtype=np.uint8, count=n * width, offset=offset).reshape(width, n)
    return np.ascontiguousarray(planes.T).view(dtype).reshape(n)


def decode_tile(raw: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode one ``ctile-v1`` tile into (x, y, rank, ix)."""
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
    return out["x"], out["y"], out["rank"], out["ix"]


def load_tiles(slug: str) -> tuple[np.ndarray, np.ndarray]:
    """Every molecule of a map in the order they load: places and ranks."""
    files = sorted((map_dir(slug) / "shuffled").rglob("*.ctile.gz"))
    if not files:
        raise SystemExit(f"no tiles in {map_dir(slug)}; build them first")
    x, y, rank, ix = (np.concatenate(c) for c in zip(*(decode_tile(gzip.decompress(f.read_bytes())) for f in files)))
    order = np.argsort(ix)
    return np.stack([x, y], axis=1)[order], rank[order].astype(np.int64)


def load_groups(slug: str) -> tuple[np.ndarray, list[dict]]:
    """The group of the molecule with rank 1, 2, ..., and the list of groups, largest first."""
    folder = map_dir(slug) / "groups"
    index = json.loads((folder / "index.json").read_text())
    assert index["base"] == 1
    return np.frombuffer(gzip.decompress((folder / index["path"]).read_bytes()), np.uint8), index["groups"]


def in_frame(xy: np.ndarray, frame: dict) -> np.ndarray:
    """Places as shares of the frame's side, y up. On the app's map y points down, so this turns it over to look the same."""
    x, y = (xy - [frame["min_x"], frame["min_y"]]).T / frame["side"]
    return np.stack([x, 1 - y], axis=1)


def select(slug: str, xy: np.ndarray, rank: np.ndarray, n: int) -> tuple[dict, np.ndarray]:
    """The sample's frame and its molecules, as rows of ``load_tiles``.

    Shared with build_explainer_space.py, which needs to know which molecule each point is.
    """
    # Outliers would squash the map into a dot. They are dropped, not clamped:
    # clamping piles them up along the frame as a visible border.
    lo, hi = np.percentile(xy, 0.2, axis=0), np.percentile(xy, 99.8, axis=0)
    inside = np.all((xy >= lo) & (xy <= hi), axis=1)
    side = float((hi - lo).max())
    middle = (lo + hi) / 2
    frame = {"min_x": float(middle[0] - side / 2), "min_y": float(middle[1] - side / 2), "side": side}

    cache = embedded_file(slug)
    known = np.isin(rank, np.load(cache)["rank"]) if cache.exists() else np.zeros(len(rank), bool)
    first = np.flatnonzero(inside & known)[:n]
    rest = np.random.default_rng(0).choice(np.flatnonzero(inside & ~known), size=n - len(first), replace=False)
    return frame, np.sort(np.concatenate([first, rest]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--sample", type=int, default=SAMPLE)
    args = ap.parse_args()

    xy, rank = load_tiles(args.dataset)
    of, groups = load_groups(args.dataset)
    frame, pick = select(args.dataset, xy, rank, min(args.sample, len(xy)))

    out = public_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.dataset}-sample.bin"
    places = np.rint(in_frame(xy[pick], frame) * SCALE).astype(np.int16)
    path.write_bytes(places.tobytes() + of[rank[pick] - 1].tobytes())
    meta = {"dataset": args.dataset, "molecules_total": len(xy), "points": len(pick), "scale": SCALE, "frame": frame, "groups": len(groups)}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{len(pick):,} of {len(xy):,} molecules in {len(groups)} groups -> {path} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
