"""Score what the map actually shows: the top of an order inside random viewports.

Deepscatter draws the best-ranked molecules up to a point budget among those
in view. For each sampled viewport and budget B we take the B best-placed
in-view molecules of an order and compare them with all molecules in view on
a screen grid:

* screen_coverage — occupied grid cells that contain a shown point, divided by
  the most a budget of B points could reach (min(1, B / occupied cells));
* density_fidelity — Spearman correlation between full and shown counts per
  occupied cell (dense regions should stay visibly dense);
* view_scaffold_share — scaffolds among the shown points / most possible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from .data import Bundle
from .metrics import Metric

GRID = 48
ZOOM_LEVELS = (1, 2, 4, 8, 16)
PER_LEVEL = 40
BUDGETS = (500, 2000, 8000)

VIEW_METRICS = (
    Metric("screen_coverage", "Occupied screen cells reached / most possible", True, 1.0, "screen"),
    Metric("density_fidelity", "Spearman of shown vs full density per cell", True, 1.0, "screen"),
    Metric("view_scaffold_share", "Scaffolds in view found / most possible", True, 1.0, "chemistry"),
)


@dataclass
class Viewport:
    level: int
    vid: int
    idx: np.ndarray  # molecules in view
    cell: np.ndarray  # grid cell of each molecule in view
    full_counts: np.ndarray  # (GRID*GRID,)
    n_scaffolds: int


def core_bounds(xy: np.ndarray, q: float = 0.03, pad: float = 0.15):
    """Same framing as the app's first view (coreBounds in DatasetPreview.tsx)."""
    lo = np.quantile(xy, q, axis=0)
    hi = np.quantile(xy, 1 - q, axis=0)
    span = hi - lo
    return lo - pad * span, hi + pad * span


def sample_viewports(bundle: Bundle, seed: int = 7) -> list[Viewport]:
    rng = np.random.default_rng(seed)
    lo, hi = core_bounds(bundle.xy)
    span = hi - lo
    inside = np.flatnonzero(((bundle.xy >= lo) & (bundle.xy <= hi)).all(axis=1))
    views: list[Viewport] = []
    for level in ZOOM_LEVELS:
        count = 1 if level == 1 else PER_LEVEL
        for vid in range(count):
            size = span / level
            centre = (lo + hi) / 2 if level == 1 else bundle.xy[rng.choice(inside)]
            v_lo = centre - size / 2
            rel = (bundle.xy - v_lo) / size
            idx = np.flatnonzero(((rel >= 0) & (rel < 1)).all(axis=1))
            if len(idx) == 0:
                continue
            g = np.minimum((rel[idx] * GRID).astype(np.int64), GRID - 1)
            cell = g[:, 1] * GRID + g[:, 0]
            sid = bundle.scaffold_id[idx]
            views.append(
                Viewport(
                    level=level,
                    vid=vid,
                    idx=idx,
                    cell=cell,
                    full_counts=np.bincount(cell, minlength=GRID * GRID),
                    n_scaffolds=len(np.unique(sid[sid >= 0])),
                )
            )
    return views


def score_views(bundle: Bundle, order: np.ndarray, views: list[Viewport]) -> list[dict]:
    position = np.empty(bundle.n, dtype=np.int64)
    position[order] = np.arange(bundle.n)
    rows = []
    for v in views:
        pos = position[v.idx]
        occupied = v.full_counts > 0
        n_occ = int(occupied.sum())
        for budget in BUDGETS:
            if len(v.idx) < 2 * budget:
                continue  # the whole view fits in the budget: every order shows the same points
            top = np.argpartition(pos, budget)[:budget]
            shown_counts = np.bincount(v.cell[top], minlength=GRID * GRID)
            reached = int((shown_counts[occupied] > 0).sum())
            rho = spearmanr(v.full_counts[occupied], shown_counts[occupied]).statistic
            sid = bundle.scaffold_id[v.idx[top]]
            rows.append(
                {
                    "level": v.level,
                    "vid": v.vid,
                    "budget": budget,
                    "in_view": len(v.idx),
                    "screen_coverage": reached / min(n_occ, budget),
                    "density_fidelity": float(rho) if np.isfinite(rho) else float("nan"),
                    "view_scaffold_share": len(np.unique(sid[sid >= 0])) / max(1, min(budget, v.n_scaffolds)),
                }
            )
    return rows
