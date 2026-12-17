"""Learned molecule embeddings from a pretrained chemical language model.

MoLFormer-XL (IBM, Apache-2.0) is a transformer trained on ~1.1B molecules from
PubChem and ZINC. Each SMILES becomes one 768-dimensional vector (the mean of
its token states), so similarity is a plain dot product instead of a Tanimoto
over sparse bits. That makes whole-dataset kernel herding affordable and gives
the map a learned space instead of MACCS bits.

The weights and the model code are loaded from the Hugging Face hub with
``trust_remote_code=True``, pinned to one revision (``REVISION``) so an upstream
change cannot alter the results or the code that runs.

Embeddings are cached under ``data/benchmark/cache/<slug>_<model>.npy``:

    python -m benchmark --dataset zinc250k --stage embed
"""

from __future__ import annotations

import os
import time

import numpy as np

from .data import cache_dir

MODEL = "ibm-research/MoLFormer-XL-both-10pct"
REVISION = "361063d0ad524ef77cf39b08469f6be770dc550f"  # 2026-07-23, "Fix tokenizer (#8)"
MODEL_KEY = "molformer"
DIM = 768
BATCH = 256
MAX_TOKENS = 202  # MoLFormer's trained context


def embedding_path(slug: str, key: str = MODEL_KEY) -> str:
    return str(cache_dir() / f"{slug}_{key}.npy")


def _device():
    import torch

    want = os.environ.get("EMBED_DEVICE")
    if want:
        return torch.device(want)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute(smiles: np.ndarray, *, batch: int = BATCH, progress_every: int = 50, out: np.ndarray | None = None) -> np.ndarray:
    """Embed every SMILES. Batches are grouped by length, so padding stays small.

    ``out`` may be a memory-mapped array, so 10M × 768 floats never have to fit in RAM.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = _device()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL, revision=REVISION, deterministic_eval=True, trust_remote_code=True
    ).eval().to(device)
    if device.type == "cuda":
        model = model.half()

    if out is None:
        out = np.empty((len(smiles), DIM), dtype=np.float32)
    order = np.argsort([len(s) if s else 0 for s in smiles], kind="stable")
    t0 = time.time()
    with torch.no_grad():
        for n, s in enumerate(range(0, len(order), batch)):
            idx = order[s : s + batch]
            texts = [smiles[i] if smiles[i] else "C" for i in idx]  # placeholder for empty input
            enc = tok(texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out[idx] = model(**enc).pooler_output.float().cpu().numpy()
            if progress_every and n and n % progress_every == 0:
                done = s + len(idx)
                rate = done / (time.time() - t0)
                print(f"    {done:,}/{len(smiles):,} ({rate:,.0f}/s, {(len(smiles) - done) / rate / 60:.0f} min left)", flush=True)
    return out


def load(slug: str, smiles: np.ndarray | None = None, *, refresh: bool = False) -> np.ndarray:
    """Cached embeddings for a dataset; computes them when missing (needs ``smiles``)."""
    path = embedding_path(slug)
    if os.path.isfile(path) and not refresh:
        arr = np.load(path, mmap_mode="r")
        if smiles is None or len(arr) == len(smiles):
            return arr  # memory-mapped: callers read what they need
        raise RuntimeError(f"{path} has {len(arr)} rows, dataset has {len(smiles)}; rerun --stage embed --refresh")
    if smiles is None:
        raise FileNotFoundError(f"{path} missing; run: python -m benchmark --dataset {slug} --stage embed")
    t0 = time.time()
    print(f"  embedding {len(smiles):,} molecules with {MODEL} on {_device()}…", flush=True)
    tmp = f"{path}.{os.getpid()}.tmp.npy"
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(smiles), DIM))
    compute(smiles, out=arr)
    arr.flush()
    del arr
    os.replace(tmp, path)
    arr = np.load(path, mmap_mode="r")
    print(f"  embedded in {time.time() - t0:.0f}s -> {path}", flush=True)
    return arr
