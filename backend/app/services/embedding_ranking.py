"""Rankings on dense molecule embeddings (see ``benchmark/embeddings.py``).

With a learned embedding, similarity is a dot product, so kernel herding can run
over the **whole dataset** instead of inside pivot cells. That removes the bias
the cell version has at small k, where nearly every cell contributes only its
most typical molecule.

Greedy herding with the cosine kernel, following Chen, Welling & Smola (2010).
With ``mu`` the mean embedding and ``s`` the sum of what is already picked, the
next pick maximises::

    mu · x − (s · x) / (t + 1)  =  x · w,   w = mu − s / (t + 1)

The first term prefers molecules typical of the dataset, the second pushes away
from what is already shown. Because the kernel is linear in the (normalised)
embedding, both terms fold into one 768-d weight vector ``w``, so each step is a
single matrix–vector product ``X @ w``.

Scoring ``x · w`` directly, rather than subtracting two running sums, also
matters for precision: as herding converges ``w`` shrinks towards zero, and the
difference of two O(1) sums would be mostly rounding error (on ZINC 10k the two
forms part ways at step 576, on a near-tie of 5e-8; this one matches a float64
reference). ``w`` is scaled to unit length before each product, which argmax
does not notice. The matrix stays in float32 on the GPU as long as it fits, so
GPU and CPU runs pick the same order; only a matrix too large for the card falls
back to half precision, where near-ties may break differently.

Herding the full order would need one pass per molecule. Instead the first
``max_picks`` get a herded order and the rest follow in random order — they only
matter at zoom levels where everything is shown anyway. On a V100 one float32
step over 1.4M molecules reads 4 GB; measured on a V100, ZINC 250k herds at
~985 picks/s (125k picks in 143 s), so 680k picks over 1.4M molecules take about
an hour; on a CPU the same run would take days, which is why the benchmark computes these
orders in a separate GPU stage (``--stage rank``).
"""

from __future__ import annotations

import time

import numpy as np

MAX_PICKS = 250_000  # herd this many; the remainder is ordered randomly
PROGRESS_EVERY = 20_000


def _torch_device(device: str | None):
    import torch

    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _prepare(embeddings: np.ndarray, device, *, half: bool = True, chunk: int = 1 << 18):
    """Row-normalised embeddings on the device (cosine kernel); half precision on a GPU if ``half``.

    Filled chunk by chunk, so the host never holds more than one float32 chunk: ``embeddings`` may
    be a memory-mapped file larger than RAM (10M × 768 float32 is 31 GB).
    """
    import torch

    dtype = torch.float16 if half and device.type == "cuda" else torch.float32
    X = torch.empty(embeddings.shape, dtype=dtype, device=device)
    for a in range(0, len(embeddings), chunk):
        part = torch.from_numpy(np.array(embeddings[a : a + chunk], dtype=np.float32))  # a writable copy
        if not torch.isfinite(part).all():
            raise ValueError(f"embeddings contain NaN/inf (rows {a:,}-{a + len(part):,}); rerun the embed stage to repair them")
        X[a : a + chunk] = torch.nn.functional.normalize(part, dim=1).to(device=device, dtype=dtype)
    return X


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
    X = _prepare(embeddings, dev, half=not _fits_float32(embeddings, dev))
    if progress:
        print(f"    herding {k:,} of {n:,} on {dev} in {X.dtype}", flush=True)

    mu = _mean_rows(X)
    s = torch.zeros_like(mu)  # sum of picked embeddings, float32
    picked = torch.zeros(n, dtype=torch.bool, device=dev)
    out = np.empty(n, dtype=np.int64)
    t0 = time.time()

    for t in range(k):
        w = mu - s / (t + 1)
        w = w / w.norm().clamp_min(1e-30)
        score = X @ w.to(X.dtype)
        score.masked_fill_(picked, float("-inf"))
        i = int(torch.argmax(score))
        out[t] = i
        picked[i] = True
        s += X[i].float()
        if progress and PROGRESS_EVERY and t and t % PROGRESS_EVERY == 0:
            rate = t / (time.time() - t0)
            print(f"    herded {t:,}/{k:,} ({rate:,.0f}/s, {(k - t) / rate / 60:.0f} min left)", flush=True)

    if k < n:
        rest = np.flatnonzero(~picked.cpu().numpy())
        out[k:] = np.random.default_rng(seed).permutation(rest)
    return out


def _fits_float32(embeddings: np.ndarray, dev) -> bool:
    """Whether a float32 copy of the matrix leaves room on the GPU for one product (score vector, mask)."""
    if dev.type != "cuda":
        return True
    import torch

    free, _ = torch.cuda.mem_get_info(dev)
    return embeddings.shape[0] * embeddings.shape[1] * 4 < 0.85 * free


def _mean_rows(X, chunk: int = 1 << 18):
    """Mean of a half-precision matrix, accumulated in float32 chunk by chunk."""
    import torch

    acc = torch.zeros(X.shape[1], dtype=torch.float32, device=X.device)
    for a in range(0, len(X), chunk):
        acc += X[a : a + chunk].float().sum(dim=0)
    return acc / len(X)


def typicality_order(embeddings: np.ndarray, *, device: str | None = None, chunk: int = 1 << 18) -> np.ndarray:
    """Most typical first (mu · x only). The ablation that shows what herding's push-away term adds.

    A single product, so it runs in float32 chunk by chunk and needs no room on the GPU.
    """
    dev = _torch_device(device)
    mu = None
    parts = []
    for pass_ in (0, 1):
        acc = 0
        for a in range(0, len(embeddings), chunk):
            X = _prepare(embeddings[a : a + chunk], dev, half=False, chunk=chunk)
            if pass_ == 0:
                acc = acc + X.sum(dim=0)
            else:
                parts.append((X @ mu).cpu().numpy())
        if pass_ == 0:
            mu = acc / len(embeddings)
    g = np.concatenate(parts)
    return np.argsort(-g, kind="stable").astype(np.int64)
