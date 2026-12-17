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
# Train-on-top-k: ridge regression on atom-pair bits (a representation no ranking uses)
# predicting RDKit properties, scored on a fixed test set that is never trained on.
MODEL_TARGETS = ("logp", "tpsa", "qed")
MODEL_TEST_SAMPLE = 10_000
MODEL_K_MAX = 50_000
RIDGE_LAMBDA = 10.0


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
    Metric("ap_mean_dist", "Mean atom-pair Tanimoto distance to nearest shown", False, 0.0, "coverage"),
    Metric("ap_p95_dist", "95th-percentile atom-pair distance to nearest shown", False, 0.0, "coverage"),
    Metric("redundancy", "Mean Tanimoto to nearest other shown molecule", False, 0.0, "diversity"),
    Metric("scaffold_share", "Scaffolds found / most possible", True, 1.0, "chemistry"),
    Metric("property_shift", "Property distribution shift (W1 / std)", False, 0.0, "distribution"),
    Metric("model_r2", "R² of a model trained on the top k (logP, TPSA, QED)", True, 1.0, "training"),
    # Scored separately on a GPU (benchmark/autoencoder.py, stage "ae"); empty until that stage ran.
    Metric("ae_mean_err", "Autoencoder trained on top k: mean reconstruction error (atom pairs)", False, 0.0, "training"),
    Metric("ae_p95_err", "Autoencoder trained on top k: 95th-percentile reconstruction error", False, 0.0, "training"),
)
AE_METRIC_NAMES = ("ae_mean_err", "ae_p95_err")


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
        self.Qap = bundle.ap[self.q_idx].astype(np.float32)
        self.qap_cnt = bundle.ap_count[self.q_idx].astype(np.float32)
        props = bundle.props
        self.prop_ok = ~np.isnan(props).any(axis=1)
        self.p_grid = np.linspace(0.005, 0.995, 100)
        full = props[self.prop_ok]
        self.full_q = np.quantile(full, self.p_grid, axis=0)
        self.full_std = full.std(axis=0)
        self.full_std[self.full_std == 0] = 1.0

        # Fixed test set and standardised targets for the train-on-top-k model.
        cols = [PROPERTY_NAMES.index(t) for t in MODEL_TARGETS]
        y = props[:, cols].astype(np.float64)
        ok = ~np.isnan(y).any(axis=1)
        self.y = np.where(ok[:, None], (y - np.nanmean(y, axis=0)) / np.nanstd(y, axis=0), 0.0)
        candidates = np.flatnonzero(ok)
        test = np.sort(np.random.default_rng(seed + 1).choice(candidates, min(MODEL_TEST_SAMPLE, len(candidates) // 5), replace=False))
        self.trainable = ok.copy()
        self.trainable[test] = False
        self.X_test = self._model_x(test)
        self.y_test = self.y[test]

    def _model_x(self, idx: np.ndarray) -> np.ndarray:
        X = np.empty((len(idx), self.b.ap.shape[1] + 1), dtype=np.float32)
        X[:, :-1] = self.b.ap[idx]
        X[:, -1] = 1.0  # intercept
        return X

    def _model_r2(self, gram: np.ndarray, xty: np.ndarray, n_train: int) -> float:
        if n_train < 10:
            return float("nan")
        w = np.linalg.solve(gram + RIDGE_LAMBDA * np.eye(len(gram)), xty)
        pred = self.X_test.astype(np.float64) @ w
        sse = ((pred - self.y_test) ** 2).sum(axis=0)
        sst = ((self.y_test - self.y_test.mean(axis=0)) ** 2).sum(axis=0)
        return float((1.0 - sse / sst).mean())

    def _ecfp(self, idx: np.ndarray):
        return self.b.ecfp[idx].astype(np.float32), self.b.ecfp_count[idx].astype(np.float32)

    def score(self, order: np.ndarray, ks: list[int]) -> list[dict]:
        rows = []
        best_sim = np.zeros(len(self.q_idx), dtype=np.float32)
        best_ap = np.zeros(len(self.q_idx), dtype=np.float32)
        dim = self.b.ap.shape[1] + 1
        gram = np.zeros((dim, dim), dtype=np.float64)
        xty = np.zeros((dim, len(MODEL_TARGETS)), dtype=np.float64)
        n_train = 0
        done = 0
        for k in ks:
            # Nearest shown molecule for each query, updated with the new part of the prefix only.
            for s in range(done, k, BLOCK):
                idx = order[s : min(k, s + BLOCK)]
                S, s_cnt = self._ecfp(idx)
                np.maximum(best_sim, _tanimoto_block(self.Q, self.q_cnt, S, s_cnt).max(axis=1), out=best_sim)
                A = self.b.ap[idx].astype(np.float32)
                a_cnt = self.b.ap_count[idx].astype(np.float32)
                np.maximum(best_ap, _tanimoto_block(self.Qap, self.qap_cnt, A, a_cnt).max(axis=1), out=best_ap)
                if s < MODEL_K_MAX:
                    train = idx[self.trainable[idx]]
                    if len(train):
                        X = self._model_x(train)
                        gram += (X.T @ X).astype(np.float64)
                        xty += X.T.astype(np.float64) @ self.y[train]
                        n_train += len(train)
            done = k
            ap_dist = 1.0 - best_ap
            dist = 1.0 - best_sim
            sel = order[:k]
            rows.append(
                {
                    "k": k,
                    "cov_mean_dist": float(dist.mean()),
                    "cov_p95_dist": float(np.quantile(dist, 0.95)),
                    "covered_04": float((best_sim >= SIM_THRESHOLD).mean()),
                    "ap_mean_dist": float(ap_dist.mean()),
                    "ap_p95_dist": float(np.quantile(ap_dist, 0.95)),
                    "redundancy": self._redundancy(sel),
                    "scaffold_share": self._scaffold_share(sel),
                    "property_shift": self._property_shift(sel),
                    "model_r2": self._model_r2(gram, xty, n_train) if k <= MODEL_K_MAX else float("nan"),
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
    ks = [100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000, 250000, 500000]
    return [k for k in ks if k <= n // 2]


__all__ = ["AE_METRIC_NAMES", "GLOBAL_METRICS", "GlobalScorer", "Metric", "PROPERTY_NAMES", "prefix_ladder"]
