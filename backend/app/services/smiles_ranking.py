import math

import numpy as np


def rank_molecules(
    embeddings: np.ndarray,
    *,
    exact_threshold: int = 50_000,
    n_clusters: int | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Assign a representativeness rank to every molecule.

    Rank 1 is the best representative of the whole set; the largest rank is the
    worst (the "rank infinity" end of the scale). Taking every molecule with
    ``rank <= k`` yields a subset of size ``k`` that is spread across the
    embedding space -- exactly what a level-of-detail renderer wants when it
    cannot draw all points at once.

    Two strategies are used depending on the set size:

    * ``n <= exact_threshold``: exact farthest-point sampling (greedy k-center).
      O(n^2) but optimal coverage; used as the accuracy reference.
    * ``n > exact_threshold``: a near-linear hierarchical approximation that
      clusters the set, runs farthest-point sampling inside each cluster, and
      merges the clusters by coverage radius. This is what scales to millions
      of molecules.

    Args:
        embeddings: Array of shape ``(n_molecules, n_features)``.
        exact_threshold: Largest ``n`` for which exact FPS is used.
        n_clusters: Number of clusters for the hierarchical path. Defaults to
            ``max(1024, isqrt(n))``, capped at ``n``.
        random_state: Seed for the clustering, for reproducible ranks.

    Returns:
        Integer array of shape ``(n_molecules,)`` with ranks in ``1..n``.
    """
    X = np.asarray(embeddings, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"embeddings must be 2D (n_molecules, n_features), got shape {X.shape}")

    n = X.shape[0]
    if n == 0:
        return np.empty((0,), dtype=np.int64)
    if n == 1:
        return np.array([1], dtype=np.int64)

    if n <= exact_threshold:
        order = _fps_order(X)
    else:
        order = _hierarchical_order(X, n_clusters=n_clusters, random_state=random_state)

    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(1, n + 1, dtype=np.int64)
    return ranks


def _fps_order(X: np.ndarray, return_radii: bool = False):
    """Exact farthest-point sampling order (greedy k-center).

    Returns point indices in selection order: ``order[0]`` is the molecule
    closest to the centroid, and each subsequent index is the molecule farthest
    from everything already selected. O(n^2) in distance work.

    With ``return_radii`` also returns, per position, the squared distance of
    the picked point to the points picked before it (``inf`` for the first).
    These radii never increase along the order.
    """
    n = X.shape[0]
    order = np.empty(n, dtype=np.int64)
    radii = np.empty(n, dtype=np.float64)

    centroid = X.mean(axis=0, keepdims=True)
    start = int(np.argmin(np.sum((X - centroid) ** 2, axis=1)))

    # min_sq_dist[i] = squared distance from i to the nearest selected point.
    # Selected points are marked with a negative sentinel so argmax skips them.
    min_sq_dist = np.sum((X - X[start]) ** 2, axis=1)
    order[0] = start
    radii[0] = np.inf
    min_sq_dist[start] = -1.0

    for i in range(1, n):
        nxt = int(np.argmax(min_sq_dist))
        order[i] = nxt
        radii[i] = min_sq_dist[nxt]
        new_sq_dist = np.sum((X - X[nxt]) ** 2, axis=1)
        np.minimum(min_sq_dist, new_sq_dist, out=min_sq_dist)
        min_sq_dist[nxt] = -1.0

    return (order, radii) if return_radii else order


# Exact FPS steps per cluster in the hierarchical order; the rest of a cluster
# is ordered by its distance to those picks (one-shot, no further updates).
EXACT_PICKS_PER_CLUSTER = 256


def _cluster_fps(Xc: np.ndarray, centroid: np.ndarray, exact_picks: int) -> tuple[np.ndarray, np.ndarray]:
    """FPS inside one cluster, starting at the member closest to the centroid.

    Returns ``(order, radii)`` over the cluster's members. The first
    ``exact_picks`` steps are exact FPS; the remaining members follow in
    decreasing distance to the picked set, so near-duplicates come last.
    radii[0] is ``inf`` (set by the caller to the inter-cluster radius).
    """
    m = Xc.shape[0]
    order = np.empty(m, dtype=np.int64)
    radii = np.empty(m, dtype=np.float64)

    start = int(np.argmin(np.sum((Xc - centroid) ** 2, axis=1)))
    min_sq = np.sum((Xc - Xc[start]) ** 2, axis=1)
    min_sq[start] = -1.0
    order[0] = start
    radii[0] = np.inf

    steps = min(m, exact_picks)
    for i in range(1, steps):
        nxt = int(np.argmax(min_sq))
        order[i] = nxt
        radii[i] = min_sq[nxt]
        np.minimum(min_sq, np.sum((Xc - Xc[nxt]) ** 2, axis=1), out=min_sq)
        min_sq[nxt] = -1.0

    if steps < m:
        rest = np.flatnonzero(min_sq >= 0)
        rest = rest[np.argsort(-min_sq[rest], kind="stable")]
        order[steps:] = rest
        radii[steps:] = min_sq[rest]

    return order, radii


def _hierarchical_order(
    X: np.ndarray,
    *,
    n_clusters: int | None,
    random_state: int,
    exact_picks: int = EXACT_PICKS_PER_CLUSTER,
) -> np.ndarray:
    """Near-linear approximation of farthest-point order for large sets.

    Exact FPS picks points in decreasing order of their distance to the points
    picked before them (the coverage radius). This approximation computes
    that radius inside clusters and merges the clusters by it:

      1. Cluster the molecules with mini-batch k-means (near-linear in ``n``).
      2. Order the cluster centroids by exact FPS; each cluster's first pick
         (its member closest to the centroid) gets the centroid's FPS radius.
      3. Inside each cluster, run FPS from that first pick and record every
         pick's radius (exact for the first ``exact_picks`` steps, then the
         distance to those picks).
      4. Sort all molecules by radius, largest first. Spread-out clusters thus
         get more early ranks than tight ones, and near-duplicates (radius 0,
         common with binary fingerprints) go to the end.

    Distances to members of neighbouring clusters are ignored, so radii at
    cluster borders are overestimated; that is the price of near-linear cost,
    roughly O(n * (n_clusters + exact_picks) * n_features).
    """
    from sklearn.cluster import MiniBatchKMeans

    n = X.shape[0]
    if n_clusters is None:
        n_clusters = max(1024, math.isqrt(n))
    n_clusters = min(n_clusters, n)

    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        batch_size=10_000,
        n_init=3,
    )
    labels = km.fit_predict(X)
    centroids = km.cluster_centers_.astype(np.float32)

    centroid_order, centroid_radii = _fps_order(centroids, return_radii=True)

    radius = np.empty(n, dtype=np.float64)
    step = np.empty(n, dtype=np.int64)  # position inside its cluster's FPS order
    cluster_pos = np.empty(n, dtype=np.int64)  # cluster's position in centroid FPS order

    by_label = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[by_label], np.arange(n_clusters + 1))
    for pos, c in enumerate(centroid_order):
        idx = by_label[bounds[c] : bounds[c + 1]]
        if idx.size == 0:
            continue
        order_c, radii_c = _cluster_fps(X[idx], centroids[c], exact_picks)
        radii_c[0] = centroid_radii[pos]
        members = idx[order_c]
        radius[members] = radii_c
        step[members] = np.arange(idx.size)
        cluster_pos[members] = pos

    # Largest radius first; ties (e.g. duplicates) round-robin over clusters.
    return np.lexsort((cluster_pos, step, -radius))
