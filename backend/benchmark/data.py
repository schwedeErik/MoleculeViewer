"""Load a dataset and the features the benchmark scores with.

``prepare_input`` exports what is needed from Postgres into one file, so the
benchmark can run where there is no database (see ``benchmark/slurm``).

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


def data_root() -> Path:
    """Where data lives: ``$CHEMMAPS_DATA`` if set (e.g. a scratch filesystem), else ``<repo>/data``."""
    env = os.environ.get("CHEMMAPS_DATA")
    return Path(env).expanduser() if env else repo_root() / "data"


def cache_dir() -> Path:
    d = data_root() / "benchmark" / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Bundle:
    slug: str
    ids: np.ndarray  # (n,) molecule ids
    smiles: np.ndarray  # (n,) object
    maccs: np.ndarray  # (n, 167) float32 0/1 — what the rankings use
    xy: np.ndarray  # (n, 2) float32 map coordinates
    live_rank: np.ndarray | None  # (n,) rank currently deployed; None for datasets built on the cluster
    ecfp: np.ndarray  # (n, 2048) uint8 0/1 — held-out fingerprint
    ecfp_count: np.ndarray  # (n,) on-bits per molecule
    ecfp_words: np.ndarray  # (n, 32) uint64, packed ECFP4 for fast Tanimoto (rankings may use it)
    ap: np.ndarray  # (n, 2048) uint8 0/1 — atom-pair fingerprint, never used by any ranking
    ap_count: np.ndarray
    scaffold_id: np.ndarray  # (n,) int32, Bemis–Murcko scaffold (−1 = invalid SMILES)
    n_scaffolds: int
    props: np.ndarray  # (n, len(PROPERTY_NAMES)) float32, NaN where RDKit failed

    @property
    def n(self) -> int:
        return len(self.ids)


@dataclass
class Inputs:
    """Just the exported input, without fingerprints or properties.

    Enough for rankings that only read embeddings (``--stage rank``), so the GPU
    job need not wait for the features job.
    """

    slug: str
    ids: np.ndarray
    smiles: np.ndarray

    @property
    def n(self) -> int:
        return len(self.ids)


def load_inputs(slug: str) -> Inputs:
    inp = np.load(input_path(slug), allow_pickle=True)
    return Inputs(slug=slug, ids=inp["ids"], smiles=inp["smiles"])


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


def _ap_for_chunk(smiles: list[str]):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=ECFP_BITS)
    out = np.zeros((len(smiles), ECFP_BITS // 8), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is not None:
            out[i] = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8))
    return out


def _workers() -> int:
    """Cores this process may use (respects Slurm's allocation, unlike os.cpu_count)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 2
    return max(1, n - 1) if n > 2 else 1


def _parallel(fn, smiles: np.ndarray):
    chunks = [smiles[i : i + 5000].tolist() for i in range(0, len(smiles), 5000)]
    with Pool(_workers()) as pool:
        return pool.map(fn, chunks)


def _compute_features(smiles: np.ndarray):
    parts = _parallel(_features_for_chunk, smiles)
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


def _save_npz(path: Path, **arrays) -> None:
    """Write atomically, so parallel jobs never read a half-written cache file."""
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def input_path(slug: str) -> Path:
    return cache_dir() / f"{slug}_input.npz"


def prepare_input(slug: str) -> Path:
    """Write everything the benchmark needs from Postgres into one file (ids, live ranks, MACCS, SMILES, map coordinates).

    With that file present the benchmark runs without a database, e.g. on a cluster.
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import eval_rq1 as rq1

    database_url = os.environ.get("DATABASE_URL", "postgresql://app:app@localhost:5432/molecules")
    base = rq1.load_dataset(database_url, slug)
    print(f"  loading map coordinates for {len(base.ids):,} molecules…", flush=True)
    xy = _load_coordinates(slug, base.ids, database_url)
    path = input_path(slug)
    _save_npz(
        path,
        ids=base.ids,
        live_rank=base.ranks,
        maccs=base.embeddings.astype(np.uint8),
        smiles=np.asarray(base.smiles, dtype=object),
        xy=xy,
    )
    return path


def _coordinates(slug: str, inp) -> np.ndarray:
    """Map coordinates: exported from the database, or the UMAP of a dataset built on the cluster."""
    if "xy" in inp.files:
        return inp["xy"]
    path = cache_dir() / f"{slug}_umap.npy"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; run: python -m benchmark --dataset {slug} --stage umap")
    return np.load(path)


def load(slug: str, *, refresh: bool = False, coordinates: bool = True) -> Bundle:
    """Load the dataset input (see prepare_input) plus the benchmark's cached features.

    ``coordinates=False`` skips the map coordinates (``xy`` is then None), so the features job of a
    cluster-built dataset can run before its UMAP exists.
    """
    if not input_path(slug).is_file():
        prepare_input(slug)
    inp = np.load(input_path(slug), allow_pickle=True)
    ids, smiles = inp["ids"], inp["smiles"]

    path = cache_dir() / f"{slug}_features.npz"
    if path.is_file() and not refresh:
        f = np.load(path)
        if not np.array_equal(f["ids"], ids):
            raise RuntimeError(f"{path} does not match the dataset; rerun with --refresh")
        fps_packed, props, scaffold_id = f["ecfp_packed"], f["props"], f["scaffold_id"]
    else:
        t0 = time.time()
        print(f"  computing ECFP4, scaffolds and properties for {len(ids):,} molecules on {_workers()} cores…", flush=True)
        fps_packed, props, scaffold_id = _compute_features(smiles)
        _save_npz(path, ids=ids, ecfp_packed=fps_packed, props=props, scaffold_id=scaffold_id)
        print(f"  features in {time.time() - t0:.0f}s", flush=True)

    ap_path = cache_dir() / f"{slug}_atompair.npz"
    if ap_path.is_file() and not refresh:
        ap_packed = np.load(ap_path)["ap_packed"]
    else:
        t0 = time.time()
        print(f"  computing atom-pair fingerprints for {len(ids):,} molecules…", flush=True)
        ap_packed = np.concatenate(_parallel(_ap_for_chunk, smiles))
        _save_npz(ap_path, ap_packed=ap_packed)
        print(f"  atom pairs in {time.time() - t0:.0f}s", flush=True)

    ecfp = np.unpackbits(fps_packed, axis=1)
    ap = np.unpackbits(ap_packed, axis=1)
    return Bundle(
        slug=slug,
        ids=ids,
        smiles=smiles,
        maccs=inp["maccs"].astype(np.float32),
        xy=_coordinates(slug, inp) if coordinates else None,
        live_rank=inp["live_rank"] if "live_rank" in inp.files else None,
        ecfp=ecfp,
        ecfp_count=ecfp.sum(axis=1, dtype=np.int32),
        ecfp_words=np.ascontiguousarray(fps_packed).view(np.uint64),
        ap=ap,
        ap_count=ap.sum(axis=1, dtype=np.int32),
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
        live_rank=None if bundle.live_rank is None else bundle.live_rank[idx],
        ecfp=bundle.ecfp[idx],
        ecfp_count=bundle.ecfp_count[idx],
        ecfp_words=bundle.ecfp_words[idx],
        ap=bundle.ap[idx],
        ap_count=bundle.ap_count[idx],
        scaffold_id=new_sid,
        n_scaffolds=int(new_sid.max()) + 1,
        props=bundle.props[idx],
    )
