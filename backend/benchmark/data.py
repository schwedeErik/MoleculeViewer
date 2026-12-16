"""Load a dataset and the features the benchmark scores with.

Rankings only ever see MACCS bits and map coordinates. The scoring uses
representations they do not see: ECFP4 fingerprints (Tanimoto), Bemis–Murcko
scaffolds and RDKit physicochemical properties. Features are computed once
and cached under ``data/benchmark/cache/``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ECFP_BITS = 2048
PROPERTY_NAMES = ("mw", "logp", "tpsa", "hbd", "hba", "rot_bonds", "rings", "fsp3", "qed")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def cache_dir() -> Path:
    d = repo_root() / "data" / "benchmark" / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Bundle:
    slug: str
    ids: np.ndarray  # (n,) molecule ids
    smiles: np.ndarray  # (n,) object
    maccs: np.ndarray  # (n, 167) float32 0/1 — what the rankings use
    xy: np.ndarray  # (n, 2) float32 map coordinates
    live_rank: np.ndarray  # (n,) rank currently deployed
    ecfp: np.ndarray  # (n, 2048) uint8 0/1 — held-out fingerprint
    ecfp_count: np.ndarray  # (n,) on-bits per molecule
    scaffold_id: np.ndarray  # (n,) int32, Bemis–Murcko scaffold (−1 = invalid SMILES)
    n_scaffolds: int
    props: np.ndarray  # (n, len(PROPERTY_NAMES)) float32, NaN where RDKit failed

    @property
    def n(self) -> int:
        return len(self.ids)


def _features_for_chunk(smiles: list[str]):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import QED, Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=ECFP_BITS)
    fps = np.zeros((len(smiles), ECFP_BITS // 8), dtype=np.uint8)
    props = np.full((len(smiles), len(PROPERTY_NAMES)), np.nan, dtype=np.float32)
    scaffolds: list[str | None] = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            scaffolds.append(None)
            continue
        fps[i] = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8))
        try:
            scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
        except Exception:
            scaffolds.append(None)
        try:
            props[i] = (
                Descriptors.MolWt(mol),
                Crippen.MolLogP(mol),
                rdMolDescriptors.CalcTPSA(mol),
                Lipinski.NumHDonors(mol),
                Lipinski.NumHAcceptors(mol),
                Lipinski.NumRotatableBonds(mol),
                rdMolDescriptors.CalcNumRings(mol),
                rdMolDescriptors.CalcFractionCSP3(mol),
                QED.qed(mol),
            )
        except Exception:
            pass
    return fps, props, scaffolds


def _compute_features(smiles: np.ndarray):
    chunks = [smiles[i : i + 5000].tolist() for i in range(0, len(smiles), 5000)]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        parts = pool.map(_features_for_chunk, chunks)
    fps = np.concatenate([p[0] for p in parts])
    props = np.concatenate([p[1] for p in parts])
    scaffold_smiles = [s for p in parts for s in p[2]]
    lookup: dict[str, int] = {}
    scaffold_id = np.array(
        [-1 if s is None else lookup.setdefault(s, len(lookup)) for s in scaffold_smiles], dtype=np.int32
    )
    return fps, props, scaffold_id


def _load_coordinates(slug: str, ids: np.ndarray, database_url: str) -> np.ndarray:
    import psycopg

    sql = """
        SELECT m.id, ST_X(m.geom), ST_Y(m.geom)
        FROM molecule_map m JOIN datasets d ON d.id = m.dataset_id
        WHERE d.slug = %s
    """
    with psycopg.connect(database_url.replace("postgresql+psycopg://", "postgresql://")) as conn:
        rows = conn.execute(sql, (slug,)).fetchall()
    arr = np.array(rows, dtype=np.float64)
    pos = {int(i): k for k, i in enumerate(arr[:, 0])}
    xy = np.empty((len(ids), 2), dtype=np.float32)
    for k, i in enumerate(ids):
        xy[k] = arr[pos[int(i)], 1:]
    return xy


def load(slug: str, *, refresh: bool = False) -> Bundle:
    """Load ids, live ranks, MACCS bits and SMILES (from the RQ1 cache or Postgres) plus benchmark features."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import eval_rq1 as rq1

    database_url = os.environ.get("DATABASE_URL", "postgresql://app:app@localhost:5432/molecules")
    base = rq1.load_dataset(database_url, slug)

    path = cache_dir() / f"{slug}_features.npz"
    if path.is_file() and not refresh:
        f = np.load(path)
        if len(f["ids"]) != len(base.ids) or not np.array_equal(f["ids"], base.ids):
            raise RuntimeError(f"{path} does not match the dataset; rerun with --refresh")
        fps_packed, props, scaffold_id, xy = f["ecfp_packed"], f["props"], f["scaffold_id"], f["xy"]
    else:
        t0 = time.time()
        print(f"  computing ECFP4, scaffolds and properties for {len(base.ids):,} molecules…", flush=True)
        fps_packed, props, scaffold_id = _compute_features(base.smiles)
        print(f"  features in {time.time() - t0:.0f}s; loading map coordinates…", flush=True)
        xy = _load_coordinates(slug, base.ids, database_url)
        np.savez_compressed(
            path, ids=base.ids, ecfp_packed=fps_packed, props=props, scaffold_id=scaffold_id, xy=xy
        )

    ecfp = np.unpackbits(fps_packed, axis=1)
    return Bundle(
        slug=slug,
        ids=base.ids,
        smiles=base.smiles,
        maccs=base.embeddings,
        xy=xy,
        live_rank=base.ranks,
        ecfp=ecfp,
        ecfp_count=ecfp.sum(axis=1, dtype=np.int32),
        scaffold_id=scaffold_id,
        n_scaffolds=int(scaffold_id.max()) + 1,
        props=props,
    )


def subset(bundle: Bundle, n: int, seed: int = 0) -> Bundle:
    """A random subset, for quick runs. Live ranks keep their relative order."""
    idx = np.sort(np.random.default_rng(seed).choice(bundle.n, size=min(n, bundle.n), replace=False))
    sid = bundle.scaffold_id[idx]
    _, remap = np.unique(sid, return_inverse=True)
    valid_offset = 1 if (sid < 0).any() else 0
    new_sid = (remap - valid_offset).astype(np.int32)
    return Bundle(
        slug=f"{bundle.slug}_sub{len(idx)}",
        ids=bundle.ids[idx],
        smiles=bundle.smiles[idx],
        maccs=bundle.maccs[idx],
        xy=bundle.xy[idx],
        live_rank=bundle.live_rank[idx],
        ecfp=bundle.ecfp[idx],
        ecfp_count=bundle.ecfp_count[idx],
        scaffold_id=new_sid,
        n_scaffolds=int(new_sid.max()) + 1,
        props=bundle.props[idx],
    )
