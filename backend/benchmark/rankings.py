"""Rankings under test. Each returns an order: molecule indices, best first.

To add a ranking, write ``def my_ranking(bundle, seed) -> np.ndarray`` and add
it to ``RANKINGS``. Deterministic rankings get ``seeds=(0,)``; random baselines
are run over several seeds so the report can show their spread.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .data import Bundle, cache_dir

STRATA = 512  # k-means clusters for the stratified baseline


@dataclass(frozen=True)
class Ranking:
    name: str
    label: str
    fn: Callable[[Bundle, int], np.ndarray]
    seeds: tuple[int, ...] = (0,)
    baseline: bool = False  # the random reference every score is normalised against


def _cached(bundle: Bundle, key: str, compute: Callable[[], np.ndarray]) -> np.ndarray:
    path = cache_dir() / f"{bundle.slug}_{key}.npy"
    if path.is_file():
        arr = np.load(path)
        if len(arr) == bundle.n:
            return arr
    arr = compute()
    np.save(path, arr)
    return arr


def live(bundle: Bundle, seed: int) -> np.ndarray:
    """The rank deployed on chemmaps.de (hierarchical FPS, closest-to-centroid within clusters)."""
    return np.argsort(bundle.live_rank, kind="stable")


def fixed(bundle: Bundle, seed: int) -> np.ndarray:
    """Hierarchical FPS with farthest-first order inside clusters, merged by coverage radius."""
    from app.services.smiles_ranking import rank_molecules

    ranks = _cached(bundle, "rank_fixed", lambda: rank_molecules(bundle.maccs))
    return np.argsort(ranks, kind="stable")


def shuffled(bundle: Bundle, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(bundle.n)


def stratified(bundle: Bundle, seed: int) -> np.ndarray:
    """Random order within MACCS k-means clusters, interleaved so every prefix is proportional."""
    from sklearn.cluster import MiniBatchKMeans

    labels = _cached(
        bundle,
        f"strata{STRATA}",
        lambda: MiniBatchKMeans(n_clusters=STRATA, random_state=0, batch_size=10_000, n_init=3)
        .fit_predict(bundle.maccs)
        .astype(np.int32),
    )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(bundle.n)
    # Position of each molecule within its cluster's random order, as a fraction of the cluster size.
    lab = labels[perm]
    by_cluster = np.argsort(lab, kind="stable")
    counts = np.bincount(lab, minlength=STRATA)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    within = np.empty(bundle.n, dtype=np.float64)
    within[by_cluster] = np.arange(bundle.n) - np.repeat(starts, counts)
    key = (within + rng.random(bundle.n)) / counts[lab]
    return perm[np.argsort(key, kind="stable")]


RANKINGS: dict[str, Ranking] = {
    r.name: r
    for r in (
        Ranking("live", "Live ranking", live),
        Ranking("fixed", "Fixed ranking", fixed),
        Ranking("stratified", "Stratified random", stratified, seeds=tuple(range(5))),
        Ranking("shuffled", "Shuffled", shuffled, seeds=tuple(range(10)), baseline=True),
    )
}
