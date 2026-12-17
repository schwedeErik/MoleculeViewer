"""Rankings on dense molecule embeddings (see ``benchmark/embeddings.py``).

With a learned embedding, similarity is a dot product, so kernel herding can run
over the **whole dataset** instead of inside pivot cells. That removes the bias
the cell version has at small k, where nearly every cell contributes only its
most typical molecule.

Greedy herding with the cosine kernel, following Chen, Welling & Smola (2010).
With ``mu`` the mean embedding and ``s`` the sum of what is already picked, the
next pick maximises::

    mu · x − (s · x) / (t + 1)

The first term prefers molecules typical of the dataset, the second pushes away
from what is already shown. Both are matrix–vector products, so one step costs a
single pass over the embedding matrix; on a GPU that is a few milliseconds.

Herding the full order would need one pass per molecule. Instead the first
``max_picks`` get a herded order and the rest follow in random order — they only
matter at zoom levels where everything is shown anyway.
"""

from __future__ import annotations

import numpy as np

MAX_PICKS = 250_000  # herd this many; the remainder is ordered randomly
PROGRESS_EVERY = 20_000


def _torch_device(device: str | None):
    import torch

    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _prepare(embeddings: np.ndarray, device):
    import torch

    X = torch.from_numpy(np.ascontiguousarray(embeddings, dtype=np.float32))
    X = torch.nn.functional.normalize(X, dim=1)  # cosine kernel
    X = X.to(device)
    return X.half() if device.type == "cuda" else X


def herding_order(
    embeddings: np.ndarray,
    *,
    max_picks: int | None = None,
    seed: int = 0,
    device: str | None = None,
    progress: bool = True,
) -> np.ndarray:
    """Whole-dataset kernel herding; returns molecule indices, best first."""
    import torch

    n = len(embeddings)
    k = min(max_picks or MAX_PICKS, n)
    dev = _torch_device(device)
    X = _prepare(embeddings, dev)

    g = (X @ X.mean(dim=0)).float()  # typicality: mu · x
    d = torch.zeros(n, dtype=torch.float32, device=dev)  # s · x, grown pick by pick
    picked = torch.zeros(n, dtype=torch.bool, device=dev)
    out = np.empty(n, dtype=np.int64)

    for t in range(k):
        score = g - d / (t + 1)
        score[picked] = float("-inf")
        i = int(torch.argmax(score))
        out[t] = i
        picked[i] = True
        d += (X @ X[i]).float()
        if progress and PROGRESS_EVERY and t and t % PROGRESS_EVERY == 0:
            print(f"    herded {t:,}/{k:,}", flush=True)

    if k < n:
        rest = np.flatnonzero(~picked.cpu().numpy())
        out[k:] = np.random.default_rng(seed).permutation(rest)
    return out


def typicality_order(embeddings: np.ndarray, *, device: str | None = None) -> np.ndarray:
    """Most typical first (mu · x only). The ablation that shows what herding's push-away term adds."""
    dev = _torch_device(device)
    X = _prepare(embeddings, dev)
    g = (X @ X.mean(dim=0)).float().cpu().numpy()
    return np.argsort(-g, kind="stable").astype(np.int64)
