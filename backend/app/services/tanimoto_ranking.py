"""Rankings in Tanimoto space on binary fingerprints (e.g. ECFP4).

Both rankings share a first step: farthest-point sampling (FPS) of ``n_pivots``
pivots with exact Tanimoto distance. Every molecule is then assigned to its
nearest pivot, which splits the set into cells of chemically similar
molecules (a k-center clustering). The two rankings differ in what the first
ranks should show:

* ``diversity_order`` — farthest-first: each next molecule is the one least
  similar to everything shown so far. Rank prefixes spread to the edges of
  chemical space, outliers early.
* ``herding_order`` — distribution-matching: cells receive ranks in
  proportion to their size, and inside each cell molecules follow kernel
  herding with the Tanimoto kernel. Each next pick moves the picked set's
  mean kernel embedding towards the cell's own, so every prefix matches the
  cell's distribution while repelling molecules similar to earlier picks
  (Chen, Welling & Smola 2010).
* ``coverage_order`` — representative-first: inside each cell, molecules are
  picked greedily to maximise the summed similarity of the cell's members to
  their nearest pick (facility location, so the first pick is the cell's
  medoid), and cells receive ranks in proportion to their size (systematic
  sampling with a random start per cell). Rank
  prefixes look like the whole set, with typical molecules first.

Fingerprints are passed packed as ``uint64`` words (``np.packbits`` rows viewed
as uint64), so one Tanimoto against all molecules is a vectorised popcount.
Cost: O(n · n_pivots · words) for the pivots plus small per-cell work. The
pivot step is the part that needs LSH or bit-count pruning at PubChem scale.
"""

from __future__ import annotations

import numpy as np

EXACT_PICKS_PER_CELL = 256
GREEDY_PICKS_PER_CELL = 64
MAX_CELL_CLIENTS = 3000  # cap on molecules a cell's greedy step scores against


def _tanimoto_to(words: np.ndarray, counts: np.ndarray, j: int) -> np.ndarray:
    inter = np.bitwise_count(words & words[j]).sum(axis=1, dtype=np.int32)
    union = counts + counts[j] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0).astype(np.float32)


def default_pivots(n: int) -> int:
    """About 60 molecules per cell, between 256 and 4096 pivots."""
    return int(min(4096, max(256, n // 60), n))


_PIVOT_CACHE: dict[tuple, tuple] = {}


def pivots(words: np.ndarray, counts: np.ndarray, n_pivots: int | None, seed: int = 0):
    """Exact Tanimoto FPS. Returns (pivot indices, their FPS radii, distance to nearest pivot, nearest pivot).

    Cached per fingerprint array within a process, since every ranking here starts with it.
    """
    key = (words.__array_interface__["data"][0], words.shape, n_pivots, seed)
    if key not in _PIVOT_CACHE:
        _PIVOT_CACHE.clear()
        _PIVOT_CACHE[key] = _pivots(words, counts, n_pivots, seed)
    return _PIVOT_CACHE[key]


def _pivots(words: np.ndarray, counts: np.ndarray, n_pivots: int | None, seed: int):
    n = len(words)
    n_pivots = min(n_pivots or default_pivots(n), n)
    rng = np.random.default_rng(seed)
    first = int(rng.integers(n))
    piv = np.empty(n_pivots, dtype=np.int64)
    radii = np.empty(n_pivots, dtype=np.float64)
    piv[0], radii[0] = first, np.inf
    min_dist = 1.0 - _tanimoto_to(words, counts, first)
    nearest = np.zeros(n, dtype=np.int32)
    for t in range(1, n_pivots):
        j = int(np.argmax(min_dist))
        piv[t], radii[t] = j, float(min_dist[j])
        d = 1.0 - _tanimoto_to(words, counts, j)
        closer = d < min_dist
        min_dist[closer] = d[closer]
        nearest[closer] = t
    min_dist[piv] = 0.0
    nearest[piv] = np.arange(n_pivots, dtype=np.int32)
    return piv, radii, min_dist, nearest


def _dense(words: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.ascontiguousarray(words).view(np.uint8), axis=1).astype(np.float32)


def _sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0).astype(np.float32)


def _cells(nearest: np.ndarray, n_cells: int) -> list[np.ndarray]:
    by_cell = np.argsort(nearest, kind="stable")
    bounds = np.searchsorted(nearest[by_cell], np.arange(n_cells + 1))
    return [by_cell[bounds[c] : bounds[c + 1]] for c in range(n_cells)]


def diversity_order(words: np.ndarray, counts: np.ndarray, n_pivots: int | None = None, seed: int = 0) -> np.ndarray:
    """Approximate Tanimoto farthest-first order (see module docstring)."""
    n = len(words)
    piv, piv_radii, min_dist, nearest = pivots(words, counts, n_pivots, seed)
    radius = np.empty(n, dtype=np.float64)
    step = np.empty(n, dtype=np.int64)
    cell_of = nearest.astype(np.int64)

    for c, idx in enumerate(_cells(nearest, len(piv))):
        # Pivot first; then FPS inside the cell, starting from each member's distance to the pivot
        # (its distance to every pivot, so borders to neighbouring cells are respected at first).
        p = piv[c]
        members = idx[idx != p]
        radius[p], step[p] = piv_radii[c], 0
        if members.size == 0:
            continue
        X = _dense(words[members])
        d = min_dist[members].astype(np.float64).copy()
        picks = min(members.size, EXACT_PICKS_PER_CELL)
        for s in range(1, picks + 1):
            j = int(np.argmax(d))
            radius[members[j]], step[members[j]] = d[j], s
            d[j] = -1.0
            if s < picks:
                sim = _sim_matrix(X, X[j : j + 1])[:, 0]
                np.minimum(d, np.where(d >= 0, 1.0 - sim, -1.0), out=d)
        rest = np.flatnonzero(d >= 0)
        if rest.size:
            rest = rest[np.argsort(-d[rest], kind="stable")]
            radius[members[rest]] = d[rest]
            step[members[rest]] = picks + 1 + np.arange(rest.size)

    return np.lexsort((cell_of, step, -radius))


def coverage_order(words: np.ndarray, counts: np.ndarray, n_pivots: int | None = None, seed: int = 0) -> np.ndarray:
    """Representative-first order: greedy medoids per cell, cells interleaved by size (see module docstring)."""
    n = len(words)
    piv, _, _, nearest = pivots(words, counts, n_pivots, seed)
    rng = np.random.default_rng(seed)
    key = np.empty(n, dtype=np.float64)
    cell_of = nearest.astype(np.int64)

    for idx in _cells(nearest, len(piv)):
        m = idx.size
        if m == 0:
            continue
        X = _dense(words[idx])
        clients = np.arange(m) if m <= MAX_CELL_CLIENTS else np.sort(rng.choice(m, MAX_CELL_CLIENTS, replace=False))
        S = _sim_matrix(X[clients], X)  # clients × candidates
        best = np.zeros(len(clients), dtype=np.float32)
        chosen = np.zeros(m, dtype=bool)
        order: list[int] = []
        for _ in range(min(m, GREEDY_PICKS_PER_CELL)):
            gain = np.maximum(S - best[:, None], 0.0).sum(axis=0)
            gain[chosen] = -1.0
            j = int(np.argmax(gain))
            order.append(j)
            chosen[j] = True
            np.maximum(best, S[:, j], out=best)
        rest = np.flatnonzero(~chosen)
        order.extend(rest[rng.permutation(rest.size)].tolist())
        # Systematic sampling with a random start per cell: a cell of m molecules places one
        # molecule in every 1/m of the order, so any prefix holds each cell in proportion to its
        # size (small cells by chance), rather than only the largest cells early on.
        key[idx[np.asarray(order, dtype=np.int64)]] = (np.arange(m) + rng.random()) / m

    return np.lexsort((cell_of, key))


HERDING_DENSE_MAX = 4000  # cells up to this size use the full kernel matrix
HERDING_PICKS_LARGE = 2000  # herding steps in larger cells; the rest follow in random order


def _herd_cell(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Kernel herding order of one cell's members against the cell's own distribution."""
    m = len(X)
    if m <= HERDING_DENSE_MAX:
        K = _sim_matrix(X, X)
        mu = K.mean(axis=1)
        column = lambda j: K[:, j]  # noqa: E731
        steps = m
    else:
        ref = rng.choice(m, HERDING_DENSE_MAX, replace=False)
        mu = _sim_matrix(X, X[ref]).mean(axis=1)
        column = lambda j: _sim_matrix(X, X[j : j + 1])[:, 0]  # noqa: E731
        steps = HERDING_PICKS_LARGE
    running = np.zeros(m, dtype=np.float64)
    chosen = np.zeros(m, dtype=bool)
    order = np.empty(m, dtype=np.int64)
    for t in range(steps):
        score = mu - running / (t + 1)
        score[chosen] = -np.inf
        j = int(np.argmax(score))
        order[t] = j
        chosen[j] = True
        running += column(j)
    if steps < m:
        rest = np.flatnonzero(~chosen)
        order[steps:] = rest[rng.permutation(rest.size)]
    return order


def herding_order(words: np.ndarray, counts: np.ndarray, n_pivots: int | None = None, seed: int = 0) -> np.ndarray:
    """Stratified kernel herding (see module docstring)."""
    n = len(words)
    piv, _, _, nearest = pivots(words, counts, n_pivots, seed)
    rng = np.random.default_rng(seed)
    key = np.empty(n, dtype=np.float64)
    for idx in _cells(nearest, len(piv)):
        m = idx.size
        if m == 0:
            continue
        order = _herd_cell(_dense(words[idx]), rng)
        # Systematic sampling with a random start per cell, as in coverage_order.
        key[idx[order]] = (np.arange(m) + rng.random()) / m
    return np.lexsort((nearest.astype(np.int64), key))
