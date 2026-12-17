"""Train-on-top-k autoencoder: how well does a model trained only on the shown molecules reconstruct all of them?

An autoencoder is trained on the first k molecules of an order and then asked to
reconstruct a fixed random sample of the whole dataset. A subset that represents
the dataset well gives a model that reconstructs everything well.

* Input is the atom-pair fingerprint, which no ranking sees (no circularity).
* Every (order, k) starts from the same weights and the same training budget.
  10% of the subset is held back for early stopping, so small subsets are not
  over-fitted: the score is the best model that could be trained from the subset alone.
* Two scores per k: mean reconstruction error (rewards covering where most
  molecules are) and the 95th-percentile error (rewards covering rare regions).
  Error = 1 − Tanimoto between the original and the reconstructed bits.

Runs on a GPU when one is available (``AE_DEVICE`` overrides), else on CPU.

Sanity check on ZINC 250k (k = 5000): a subset drawn from only 5 of 512 k-means
clusters scores 0.381 mean error against 0.363 for a random subset, 5% worse.
Fingerprint bits are local substructures, so an autoencoder learns them from
almost any part of chemistry. The measure separates absurd subsets from random,
but is too insensitive to separate real rankings; treat it as a secondary measure.
"""

from __future__ import annotations

import os
import time

import numpy as np

from .data import Bundle

AE_KS = (500, 1000, 2500, 5000, 10000, 25000, 50000)
EVAL_SAMPLE = 20_000
HIDDEN = 1024
LATENT = 256
STEPS = int(os.environ.get("AE_MAX_STEPS", 3000))  # upper bound; early stopping usually ends sooner
CHECK_EVERY = 100
PATIENCE = 10  # checks without improvement before stopping
VAL_SHARE = 0.1
BATCH = 256
LR = 1e-3
INIT_SEED = 7  # the same starting weights for every order and k


def _device():
    import torch

    want = os.environ.get("AE_DEVICE")
    if want:
        return torch.device(want)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _model(dim: int):
    import torch
    from torch import nn

    torch.manual_seed(INIT_SEED)
    return nn.Sequential(
        nn.Linear(dim, HIDDEN), nn.ReLU(),
        nn.Linear(HIDDEN, LATENT), nn.ReLU(),
        nn.Linear(LATENT, HIDDEN), nn.ReLU(),
        nn.Linear(HIDDEN, dim),
    )


class AutoencoderScorer:
    """Scores prefixes of an order by reconstruction of a fixed random sample of the dataset."""

    def __init__(self, bundle: Bundle, seed: int = 321, steps: int = STEPS):
        import torch

        self.b = bundle
        self.steps = steps
        self.device = _device()
        rng = np.random.default_rng(seed)
        self.eval_idx = np.sort(rng.choice(bundle.n, size=min(EVAL_SAMPLE, bundle.n), replace=False))
        self.X_eval = torch.from_numpy(bundle.ap[self.eval_idx].astype(np.float32)).to(self.device)

    def ks(self) -> list[int]:
        return [k for k in AE_KS if k <= self.b.n // 2]

    def _train(self, idx: np.ndarray, seed: int):
        import copy

        import torch

        dev = self.device
        rng = np.random.default_rng(seed)
        idx = rng.permutation(idx)
        n_val = max(50, int(len(idx) * VAL_SHARE))
        X = torch.from_numpy(self.b.ap[idx[n_val:]].astype(np.float32)).to(dev)
        V = torch.from_numpy(self.b.ap[idx[:n_val]].astype(np.float32)).to(dev)
        model = _model(X.shape[1]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        gen = torch.Generator(device=dev).manual_seed(seed)
        best, best_state, bad = float("inf"), None, 0
        for step in range(1, self.steps + 1):
            model.train()
            batch = X[torch.randint(0, len(X), (min(BATCH, len(X)),), device=dev, generator=gen)]
            opt.zero_grad(set_to_none=True)
            loss_fn(model(batch), batch).backward()
            opt.step()
            if step % CHECK_EVERY == 0:
                model.eval()
                with torch.no_grad():
                    val = float(loss_fn(model(V), V))
                if val < best - 1e-5:
                    best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    if bad >= PATIENCE:
                        break
        if best_state is not None:
            model.load_state_dict(best_state)
        self.last_steps = step
        return model

    def _errors(self, model) -> np.ndarray:
        import torch

        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(self.X_eval), 4096):
                x = self.X_eval[s : s + 4096]
                r = (model(x) > 0).float()  # sigmoid > 0.5
                inter = (x * r).sum(1)
                union = x.sum(1) + r.sum(1) - inter
                sim = torch.where(union > 0, inter / union, torch.ones_like(union))
                out.append((1.0 - sim).cpu().numpy())
        return np.concatenate(out)

    def score(self, order: np.ndarray, ks: list[int] | None = None, train_seed: int = 0) -> list[dict]:
        rows = []
        for k in ks or self.ks():
            t = time.time()
            err = self._errors(self._train(order[:k], train_seed))
            rows.append(
                {
                    "k": k,
                    "ae_mean_err": float(err.mean()),
                    "ae_p95_err": float(np.quantile(err, 0.95)),
                    "ae_steps": self.last_steps,
                    "ae_seconds": time.time() - t,
                }
            )
        return rows
