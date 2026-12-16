"""Metrics on the top-k prefix of an order, scored in held-out representations.

Every metric has a direction and an ideal value. The report turns each score
into "gap closed": the share of the distance from random order to the ideal
that a ranking covers (0 = no better than random, 1 = ideal, < 0 = worse).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import PROPERTY_NAMES, Bundle

SIM_THRESHOLD = 0.4  # ECFP4 Tanimoto at which two molecules count as related
QUERY_SAMPLE = 3000  # molecules whose distance to the shown set is measured
REDUNDANCY_SAMPLE = 1000
BLOCK = 4096


@dataclass(frozen=True)
class Metric:
    name: str
    label: str
    higher_is_better: bool
    ideal: float
    group: str


GLOBAL_METRICS = (
    Metric("cov_mean_dist", "Mean Tanimoto distance to nearest shown", False, 0.0, "coverage"),
    Metric("cov_p95_dist", "95th-percentile Tanimoto distance to nearest shown", False, 0.0, "coverage"),
    Metric("covered_04", f"Share with a shown neighbour (Tanimoto ≥ {SIM_THRESHOLD})", True, 1.0, "coverage"),
    Metric("redundancy", "Mean Tanimoto to nearest other shown molecule", False, 0.0, "diversity"),
    Metric("scaffold_share", "Scaffolds found / most possible", True, 1.0, "chemistry"),
    Metric("property_shift", "Property distribution shift (W1 / std)", False, 0.0, "distribution"),
)


def _tanimoto_block(A: np.ndarray, a_cnt: np.ndarray, B: np.ndarray, b_cnt: np.ndarray) -> np.ndarray:
    inter = A @ B.T
    union = a_cnt[:, None] + b_cnt[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        sim = np.where(union > 0, inter / union, 0.0)
    return sim.astype(np.float32, copy=False)


class GlobalScorer:
    """Scores prefixes of an order; the query sample is fixed so all orders see the same queries."""

    def __init__(self, bundle: Bundle, seed: int = 123):
        self.b = bundle
        rng = np.random.default_rng(seed)
        self.q_idx = np.sort(rng.choice(bundle.n, size=min(QUERY_SAMPLE, bundle.n), replace=False))
        self.Q = bundle.ecfp[self.q_idx].astype(np.float32)
        self.q_cnt = bundle.ecfp_count[self.q_idx].astype(np.float32)
        props = bundle.props
        self.prop_ok = ~np.isnan(props).any(axis=1)
        self.p_grid = np.linspace(0.005, 0.995, 100)
        full = props[self.prop_ok]
        self.full_q = np.quantile(full, self.p_grid, axis=0)
        self.full_std = full.std(axis=0)
        self.full_std[self.full_std == 0] = 1.0

    def _ecfp(self, idx: np.ndarray):
        return self.b.ecfp[idx].astype(np.float32), self.b.ecfp_count[idx].astype(np.float32)

    def score(self, order: np.ndarray, ks: list[int]) -> list[dict]:
        rows = []
        best_sim = np.zeros(len(self.q_idx), dtype=np.float32)
        done = 0
        for k in ks:
            # Nearest shown molecule for each query, updated with the new part of the prefix only.
            for s in range(done, k, BLOCK):
                idx = order[s : min(k, s + BLOCK)]
                S, s_cnt = self._ecfp(idx)
                np.maximum(best_sim, _tanimoto_block(self.Q, self.q_cnt, S, s_cnt).max(axis=1), out=best_sim)
            done = k
            dist = 1.0 - best_sim
            sel = order[:k]
            rows.append(
                {
                    "k": k,
                    "cov_mean_dist": float(dist.mean()),
                    "cov_p95_dist": float(np.quantile(dist, 0.95)),
                    "covered_04": float((best_sim >= SIM_THRESHOLD).mean()),
                    "redundancy": self._redundancy(sel),
                    "scaffold_share": self._scaffold_share(sel),
                    "property_shift": self._property_shift(sel),
                }
            )
        return rows

    def _redundancy(self, sel: np.ndarray) -> float:
        if len(sel) < 2:
            return float("nan")
        rng = np.random.default_rng(len(sel))
        sample = sel if len(sel) <= REDUNDANCY_SAMPLE else rng.choice(sel, REDUNDANCY_SAMPLE, replace=False)
        A, a_cnt = self._ecfp(sample)
        best = np.zeros(len(sample), dtype=np.float32)
        for s in range(0, len(sel), BLOCK):
            idx = sel[s : s + BLOCK]
            B, b_cnt = self._ecfp(idx)
            sim = _tanimoto_block(A, a_cnt, B, b_cnt)
            sim[sample[:, None] == idx[None, :]] = -1.0  # not itself
            np.maximum(best, sim.max(axis=1), out=best)
        return float(best.mean())

    def _scaffold_share(self, sel: np.ndarray) -> float:
        sid = self.b.scaffold_id[sel]
        found = len(np.unique(sid[sid >= 0]))
        return found / max(1, min(len(sel), self.b.n_scaffolds))

    def _property_shift(self, sel: np.ndarray) -> float:
        p = self.b.props[sel][self.prop_ok[sel]]
        if len(p) < 2:
            return float("nan")
        q = np.quantile(p, self.p_grid, axis=0)
        return float((np.abs(q - self.full_q).mean(axis=0) / self.full_std).mean())


def prefix_ladder(n: int) -> list[int]:
    ks = [100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000]
    return [k for k in ks if k <= n // 2]


__all__ = ["GLOBAL_METRICS", "GlobalScorer", "Metric", "PROPERTY_NAMES", "prefix_ladder"]
