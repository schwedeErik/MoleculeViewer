"""MoLFormer embeddings of a large SMILES file, for a map without a ranking.

The rankings did not beat random order, so maps built this way have none: the molecules get one
random order (``<slug>_order_random.npy``: the molecule at rank 1, 2, ...), which is the order they
load in and the key of the SMILES store. ``benchmark/pilot_map_settings.py`` takes it from there
(neighbours, groups, UMAP, map).

* ``input``  reads the parquet file, drops rows RDKit cannot read, writes ``<slug>_input.npz`` and
             the order. ``--sha256`` checks the list ("number<TAB>SMILES" lines) against a known one;
             ``--drop`` leaves out a molecule that list lacks (RDKit versions differ in what they read)
* ``embed``  one shard of the embeddings per job; a shard that is already there is skipped, so jobs on
             GPUs and on CPUs can work through the same list from both ends
* ``merge``  puts the shards into ``<slug>_molformer.npy``

Slurm: ``benchmark/slurm/unranked.slurm``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import data
from .embeddings import DIM, compute, embedding_path

SEED = 42


def random_order(n: int) -> np.ndarray:
    """Molecule at each rank; the app side uses the same call to sort its SMILES."""
    return np.random.default_rng(SEED).permutation(n)


def _readable(smiles: list[str]) -> list[bool]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return [Chem.MolFromSmiles(s) is not None for s in smiles]


def read_input(slug: str, parquet: Path, sha256: str | None, drop: list[str], cpus: int) -> None:
    import pyarrow.parquet as pq

    smiles = pq.read_table(parquet, columns=["smiles"]).column("smiles").to_pylist()
    step = 20_000
    with ProcessPoolExecutor(cpus) as pool:
        ok = [x for part in pool.map(_readable, [smiles[a : a + step] for a in range(0, len(smiles), step)]) for x in part]
    kept = [s for s, good in zip(smiles, ok) if good and s not in drop]
    print(f"{sum(ok):,} of {len(smiles):,} molecules can be read, {len(kept):,} kept", flush=True)
    digest = hashlib.sha256()
    for a in range(0, len(kept), 100_000):
        digest.update("".join(f"{i}\t{s}\n" for i, s in enumerate(kept[a : a + 100_000], a + 1)).encode())
    print(f"sha256 {digest.hexdigest()}")
    if sha256 and digest.hexdigest() != sha256:
        raise SystemExit("this is not the expected list of molecules")
    data._save_npz(data.input_path(slug), ids=np.arange(1, len(kept) + 1), smiles=np.array(kept, dtype=object))
    np.save(data.cache_dir() / f"{slug}_order_random.npy", random_order(len(kept)))


def _part(slug: str, shard: int, shards: int) -> Path:
    path = Path(embedding_path(slug))
    return path.with_name(f"{path.stem}_part{shard}of{shards}.npy")


def _bounds(n: int, shard: int, shards: int) -> tuple[int, int]:
    return n * shard // shards, n * (shard + 1) // shards


def embed(slug: str, shard: int, shards: int) -> None:
    path = _part(slug, shard, shards)
    if path.exists():
        print(f"{path} exists")
        return
    smiles = np.load(data.input_path(slug), allow_pickle=True)["smiles"]
    a, b = _bounds(len(smiles), shard, shards)
    print(f"molecules {a:,} to {b:,}", flush=True)
    vec = compute(smiles[a:b], progress_every=100)
    if not np.isfinite(vec).all():
        raise SystemExit("NaN or inf in the embeddings")
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    np.save(tmp, vec)
    tmp.replace(path)


def merge(slug: str, shards: int) -> None:
    n = len(np.load(data.cache_dir() / f"{slug}_order_random.npy", mmap_mode="r"))
    path = Path(embedding_path(slug))
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, DIM))
    for shard in range(shards):
        a, b = _bounds(n, shard, shards)
        part = np.load(_part(slug, shard, shards), mmap_mode="r")
        if part.shape != (b - a, DIM):
            raise SystemExit(f"shard {shard} holds {part.shape}, not {(b - a, DIM)}")
        for c in range(0, b - a, 200_000):
            out[a + c : a + min(c + 200_000, b - a)] = part[c : c + 200_000]
    out.flush()
    del out
    tmp.replace(path)
    for shard in range(shards):
        _part(slug, shard, shards).unlink()
    print(f"{path}: {n:,} x {DIM}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["input", "embed", "merge"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--parquet", type=Path, help="input: file with a smiles column")
    ap.add_argument("--sha256", help="input: stop unless the list has this checksum")
    ap.add_argument("--drop", action="append", default=[], help="input: SMILES to leave out (repeatable)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=32)
    ap.add_argument("--cpus", type=int, default=data._workers())
    args = ap.parse_args()
    start = time.time()
    if args.stage == "input":
        if not args.parquet:
            ap.error("input needs --parquet")
        read_input(args.dataset, args.parquet, args.sha256, args.drop, args.cpus)
    elif args.stage == "embed":
        embed(args.dataset, args.shard, args.shards)
    else:
        merge(args.dataset, args.shards)
    print(f"done in {time.time() - start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
