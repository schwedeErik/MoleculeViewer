"""MoLFormer-XL embeddings: one dense vector per molecule.

MoLFormer-XL (IBM, Apache-2.0) is a transformer trained on ~1.1B molecules from
PubChem and ZINC. It replaces hand-designed fingerprints with a learned
representation: every SMILES becomes 768 floats, and similarity is a plain dot
product instead of a Tanimoto over sparse bits.

The weights and the model's own code come from the Hugging Face hub with
``trust_remote_code=True``, pinned to one revision so an upstream change cannot
alter the results or the code that runs. Download them once on a login node if
the compute nodes have no internet (see ``scripts/README_slurm.md``).

A GPU is used when available; ``MOLFORMER_DEVICE`` overrides the choice.
"""

from __future__ import annotations

import os
import time
from typing import Sequence

import numpy as np

MODEL = "ibm-research/MoLFormer-XL-both-10pct"
REVISION = "361063d0ad524ef77cf39b08469f6be770dc550f"  # 2026-07-23, "Fix tokenizer (#8)"
DIM = 768
BATCH = 256
MAX_TOKENS = 202  # MoLFormer's trained context


def device():
    import torch

    want = os.environ.get("MOLFORMER_DEVICE")
    if want:
        return torch.device(want)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(dev=None):
    """Tokenizer and model, moved to the device and set to half precision on GPU."""
    import torch  # noqa: F401
    from transformers import AutoModel, AutoTokenizer

    dev = dev or device()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    model = (
        AutoModel.from_pretrained(MODEL, revision=REVISION, deterministic_eval=True, trust_remote_code=True)
        .eval()
        .to(dev)
    )
    if dev.type == "cuda":
        model = model.half()
    return tok, model, dev


def embed(
    smiles: Sequence[str],
    *,
    batch: int = BATCH,
    show_progress: bool = True,
    progress_every: int = 100,
) -> np.ndarray:
    """Embed every SMILES into a (n, 768) float32 array, row-aligned with the input.

    Batches are grouped by length so padding stays small; the result is written
    back in the caller's order.
    """
    import torch

    n = len(smiles)
    out = np.empty((n, DIM), dtype=np.float32)
    if n == 0:
        return out

    tok, model, dev = load_model()
    order = np.argsort([len(s) if s else 0 for s in smiles], kind="stable")
    t0 = time.time()
    with torch.no_grad():
        for b, start in enumerate(range(0, n, batch)):
            idx = order[start : start + batch]
            texts = [smiles[i] if smiles[i] else "C" for i in idx]  # placeholder for empty input
            enc = tok(texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
            enc = {k: v.to(dev) for k, v in enc.items()}
            out[idx] = model(**enc).pooler_output.float().cpu().numpy()
            if show_progress and progress_every and b and b % progress_every == 0:
                done = start + len(idx)
                rate = done / (time.time() - t0)
                left = (n - done) / rate / 60
                print(f"    embedded {done:,}/{n:,} ({rate:,.0f}/s, {left:.0f} min left)", flush=True)
    if show_progress:
        print(f"    embedded {n:,} molecules in {time.time() - t0:.0f}s on {dev}", flush=True)
    return out
