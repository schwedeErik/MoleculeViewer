"""Pilot stages 2 and 3: an encoder that draws the map, and placing held-out molecules with it.

Stages 2 and 3 of ``docs/reference_map_proposal_2026-12.md`` (section 5). It uses the same random
subsample as stage 1 (``pilot_merged_graph``) and holds out ``--heldout`` molecules. The rest are
the reference molecules. On them it builds each neighbour graph named in ``--graphs``
(``molformer``, ``ecfp``, ``union``, ``intersection``; merged as in stage 1) and lays it out:

* ``umap``            umap-learn's own layout of that graph. Held-out molecules are placed with
                      ``UMAP.transform``, which only single-source graphs support.
* ``encoder[input]``  a small network (input -> x, y) trained on the same graph with UMAP's loss,
                      the Parametric UMAP recipe in PyTorch. It draws its own map; held-out
                      molecules are placed with one forward pass.
* ``regress[input]``  the same network trained to reproduce the ``umap`` layout. Reference
                      molecules keep their ``umap`` positions and held-out ones are placed with a
                      forward pass: placing onto a map that already exists, without moving it.

Networks are trained once per ``--inputs``: ``molformer`` (the 768-D embedding, standardised per
feature) or ``ecfp`` (the 2048 bits, which a browser can compute with RDKit.js). A regress network
trains on 95% of the reference molecules; its fit error on the other 5% shows whether it
generalises or memorises.

Every map is scored with the stage-1 metrics (property R², scaffold share, neighbour recall,
density), always with neighbours taken among the reference molecules, for two query sets:

* ``fitted``  20k reference molecules (the stage-1 queries)
* ``placed``  the held-out molecules, standing in for a user's own dataset

For placed molecules it also tests the proposal's novelty flag. ``local`` novelty is 1 minus the
highest Tanimoto similarity to the 15 reference molecules drawn nearest, which a browser can compute
from the SMILES around the placed point. ``global`` novelty is 1 minus the highest similarity to
any reference molecule. A useful flag follows global novelty and predicts the placement error (the
molecule's own property error from its map neighbours).

Pre-registered before the first run: the intersection graph is preferred over the MoLFormer graph
if, for the same kind of network and input and on both fitted and placed molecules, its scaffold
share is at least ``SCAFFOLD_GAIN`` times the MoLFormer graph's and its property R²@15 at most
``PROP_LOSS`` lower (for ``regress`` the fitted molecules are the ``umap`` layout's). Stage 1
(non-parametric, all molecules fitted) gave 1.41x and -0.008.

Run from ``backend/`` on a GPU node (it runs on CPU too, slowly):

    python -m benchmark.pilot_encoder --dataset chembl_mf
    python -m benchmark.pilot_encoder --dataset zinc250k --n 3000 --queries 800 --heldout 600 \\
        --steps 200 --regress-steps 200 --batch 512 --repeats 1          # smoke test

Writes ``data/benchmark/<slug>/pilot_encoder.md`` and ``.json``; map positions to
``data/benchmark/cache/<slug>_pilot_encoder.npz`` and each encoder's weights to
``data/benchmark/cache/<slug>_<kind>_<graph>_<input>_r<repeat>.pt``.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import warnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from . import data
from .pilot_merged_graph import K, K_PROP, METRICS, _mean_sd, composition_seed, fit_umap, load_subsample, overlap

K_MAX = max(K, *K_PROP)
GRAPHS = ("molformer", "ecfp", "union", "intersection")
INPUTS = ("molformer", "ecfp")
KINDS = {"encoder": "graph", "regress": "regress"}  # network kind -> train_encoder mode
SPLITS = ("fitted", "placed")
SCAFFOLD_GAIN = 1.25
PROP_LOSS = 0.015
NOVELTY = ("local_vs_global", "local_vs_error", "global_vs_error", "error_ratio_top10")


# ---------------------------------------------------------------- reference neighbours and metrics


class Reference:
    """The reference molecules (the map), with what exact neighbour searches against them need."""

    def __init__(self, ref, ecfp, mf):
        self.ref = ref
        self.bits = ecfp[ref].astype(np.float32)
        self.count = self.bits.sum(axis=1)
        self.mf = mf[ref]


def _knn_columns(sim, n_rows, self_col, k, chunk):
    """k most similar reference molecules per query row (self excluded), as reference positions."""
    idx = np.empty((n_rows, k), np.int64)
    val = np.empty((n_rows, k), np.float32)
    for a in range(0, n_rows, chunk):
        b = min(a + chunk, n_rows)
        S = sim(a, b)
        sc = self_col[a:b]
        rows = np.flatnonzero(sc >= 0)
        S[rows, sc[rows]] = -np.inf
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        s = np.take_along_axis(S, part, axis=1)
        order = np.argsort(-s, axis=1, kind="stable")
        idx[a:b] = np.take_along_axis(part, order, axis=1)
        val[a:b] = np.take_along_axis(s, order, axis=1)
    return idx, val


class Scorer:
    """Stage-1 metrics for one query set, with neighbours always among the reference molecules."""

    def __init__(self, reference, queries, ecfp, mf, words, props, scaffold, chunk):
        ref = reference.ref
        self.ref, self.q = ref, queries
        at = np.minimum(np.searchsorted(ref, queries), len(ref) - 1)
        self.self_col = np.where(ref[at] == queries, at, -1)  # -1: query is not a reference molecule
        qbits = ecfp[queries].astype(np.float32)
        qcount = qbits.sum(axis=1)

        def tanimoto(a, b):
            inter = qbits[a:b] @ reference.bits.T
            return inter / np.maximum(qcount[a:b, None] + reference.count[None, :] - inter, 1)

        def cosine(a, b):
            return mf[queries[a:b]] @ reference.mf.T

        i, s = _knn_columns(tanimoto, len(queries), self.self_col, K_MAX, chunk)
        self.ecfp_nb, self.ecfp_sim = ref[i], s
        i, s = _knn_columns(cosine, len(queries), self.self_col, K_MAX, chunk)
        self.mf_nb, mf_sim = ref[i], s
        self.ecfp_r15 = 1.0 - self.ecfp_sim[:, K - 1]
        self.mf_r15 = 1.0 - mf_sim[:, K - 1]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.z = (props - np.nanmean(props, axis=0)) / np.nanstd(props, axis=0)
        self.prop_ok = np.isfinite(self.z[queries]).all(axis=1)
        self.scaffold = scaffold
        rings = props[queries, data.PROPERTY_NAMES.index("rings")]
        self.scaf_ok = (scaffold[queries] >= 0) & (rings > 0)
        self.words, self.ecfp_count = words, ecfp.sum(axis=1)

    def map_neighbours(self, pos):
        """k nearest reference molecules on the map (self excluded), as subsample indices."""
        d, i = cKDTree(pos[self.ref]).query(pos[self.q], k=K_MAX + 1, workers=-1)
        keep = i != self.self_col[:, None]
        keep[keep.all(axis=1), -1] = False
        return self.ref[i[keep].reshape(len(self.q), K_MAX)], d[keep].reshape(len(self.q), K_MAX)

    def metrics(self, nb, r15):
        out = {}
        zq = self.z[self.q]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for k in K_PROP:
                pred = np.nanmean(self.z[nb[:, :k]], axis=1)
                ok = self.prop_ok & np.isfinite(pred).all(axis=1)
                res = ((pred[ok] - zq[ok]) ** 2).sum(axis=0)
                tot = ((zq[ok] - zq[ok].mean(axis=0)) ** 2).sum(axis=0)
                out[f"prop_r2@{k}"] = float(np.mean(1.0 - res / tot))
        same = self.scaffold[nb[:, :K]] == self.scaffold[self.q][:, None]
        out["scaffold"] = float(same[self.scaf_ok].mean())
        out["ecfp_rec"] = overlap(nb[:, :K], self.ecfp_nb[:, :K])
        out["mf_rec"] = overlap(nb[:, :K], self.mf_nb[:, :K])
        out["density"] = float(
            spearmanr(np.log(np.maximum(self.ecfp_r15, 1e-6)), np.log(np.maximum(r15, 1e-9))).statistic
        )
        return out

    def novelty(self, nb):
        """How well local novelty (from the drawn neighbours) flags badly placed molecules."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            pred = np.nanmean(self.z[nb[:, :K]], axis=1)
            error = np.nanmean(np.abs(pred - self.z[self.q]), axis=1)
        inter = np.bitwise_count(self.words[self.q][:, None, :] & self.words[nb[:, :K]]).sum(axis=2)
        union = self.ecfp_count[self.q][:, None] + self.ecfp_count[nb[:, :K]] - inter
        local = 1.0 - (inter / np.maximum(union, 1)).max(axis=1)
        glob = 1.0 - self.ecfp_sim[:, 0]
        ok = np.isfinite(error)
        top = local[ok] >= np.quantile(local[ok], 0.9)
        return {
            "local_vs_global": float(spearmanr(local, glob).statistic),
            "local_vs_error": float(spearmanr(local[ok], error[ok]).statistic),
            "global_vs_error": float(spearmanr(glob[ok], error[ok]).statistic),
            "error_ratio_top10": float(error[ok][top].mean() / error[ok][~top].mean()),
        }


# ---------------------------------------------------------------- the encoder


def make_encoder(d_in: int):
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(d_in, 1024), nn.GELU(),
        nn.Linear(1024, 512), nn.GELU(),
        nn.Linear(512, 256), nn.GELU(),
        nn.Linear(256, 2),
    )


def train_encoder(X, ref, *, mode, graph, target, device, steps, batch, lr, neg_rate, seed, log_every):
    """Train input -> (x, y) for the molecules in ``ref``. ``X`` is a tensor on ``device`` with one
    row per subsample molecule. Two modes:

    * ``graph``    UMAP's cross-entropy on ``graph``: each step samples ``batch`` edges in proportion
                   to their weight and pulls their ends together, and pushes every head away from
                   ``neg_rate`` random tails of the same batch. The encoder draws its own map.
    * ``regress``  squared error to ``target``, umap-learn's layout of the same graph: the encoder
                   learns where the existing map puts each molecule, to place new ones there.

    Returns the network and the affine map from its output to map coordinates.
    """
    import torch
    from umap.umap_ import find_ab_params

    if mode == "graph":
        a, b = (float(v) for v in find_ab_params(1.0, 0.1))  # the maps' spread and min_dist
        coo = graph.tocoo()
        keep = coo.data >= coo.data.max() / 200.0  # UMAP's layout drops these weak edges too
        heads = torch.as_tensor(ref[coo.row[keep]], dtype=torch.long, device=device)
        tails = torch.as_tensor(ref[coo.col[keep]], dtype=torch.long, device=device)
        cdf = torch.cumsum(torch.as_tensor(coo.data[keep], dtype=torch.float64, device=device), 0)
        mu, sd = np.zeros(2, np.float32), np.ones(2, np.float32)
    else:
        mu, sd = target.mean(axis=0), target.std(axis=0)
        Y = torch.as_tensor((target - mu) / sd, dtype=torch.float32, device=device)
        ref_t = torch.as_tensor(ref, dtype=torch.long, device=device)

    torch.manual_seed(seed)
    net = make_encoder(X.shape[1]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)
    t0, running = time.time(), 0.0
    for step in range(1, steps + 1):
        if mode == "graph":
            e = torch.searchsorted(cdf, torch.rand(batch, device=device, dtype=torch.float64) * cdf[-1])
            e = e.clamp_max(len(cdf) - 1)
            zh = net(X[heads[e]].float())
            zt = net(X[tails[e]].float())
            neg = zt[torch.randint(0, batch, (batch * neg_rate,), device=device)]
            t_pos = a * ((zh - zt).pow(2).sum(1) + 1e-6).pow(b)
            t_neg = a * ((zh.repeat(neg_rate, 1) - neg).pow(2).sum(1) + 1e-6).pow(b)
            # -log q for edges, -log(1 - q) for negatives, with q = 1 / (1 + t)
            loss = torch.log1p(t_pos).mean() + neg_rate * (torch.log1p(t_neg) - torch.log(t_neg)).mean()
        else:
            i = torch.randint(0, len(ref), (batch,), device=device)
            loss = (net(X[ref_t[i]].float()) - Y[i]).pow(2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running += float(loss.detach())
        if step % log_every == 0 or step == steps:
            n = log_every if step % log_every == 0 else step % log_every
            print(f"      step {step:6d}/{steps}  loss {running / n:.4f}  {time.time() - t0:5.0f}s", flush=True)
            running = 0.0
    return net, (mu, sd)


def embed(net, X, scale, batch=65536) -> np.ndarray:
    import torch

    net.eval()
    with torch.no_grad():
        out = [net(X[i : i + batch].float()).cpu().numpy() for i in range(0, len(X), batch)]
    net.train()
    mu, sd = scale
    return (np.concatenate(out) * sd + mu).astype(np.float32)


# ---------------------------------------------------------------- graphs on the reference molecules


def build_graphs(names, ref, held, ecfp, mf, cpus):
    """Per graph: (fuzzy graph over ref, umap positions for ref, umap positions for held or None)."""
    singles, out = {}, {}

    def single(name):
        if name not in singles:
            X, metric = (mf, "euclidean") if name == "molformer" else (ecfp, "jaccard")
            t0 = time.time()
            singles[name] = fit_umap(X[ref], metric, cpus)
            print(f"  UMAP on {name} reference molecules in {time.time() - t0:.0f}s", flush=True)
        return singles[name]

    for name in names:
        t0 = time.time()
        if name in ("molformer", "ecfp"):
            model = single(name)
            X = mf if name == "molformer" else ecfp
            placed = np.asarray(model.transform(X[held]), dtype=np.float32)
            print(f"  placed {len(held):,} held-out molecules with UMAP.transform in {time.time() - t0:.0f}s", flush=True)
        else:
            a, b = single("molformer"), single("ecfp")
            with composition_seed(1000):
                model = a + b if name == "union" else a * b
            placed = None
            print(f"  {name} graph and layout in {time.time() - t0:.0f}s", flush=True)
        out[name] = (model.graph_.tocsr(), np.asarray(model.embedding_, dtype=np.float32), placed)
    del singles
    gc.collect()
    return out


# ---------------------------------------------------------------- report


def summarise(results, fit_error, graphs, kinds, inputs):
    def m(key, split, metric):
        return _mean_sd(results[key][split][metric])[0]

    def gap(a, sa, b, sb):
        return (
            f"property R²@15 {m(a, sa, 'prop_r2@15') - m(b, sb, 'prop_r2@15'):+.3f}, "
            f"scaffold {m(a, sa, 'scaffold') - m(b, sb, 'scaffold'):+.3f}"
        )

    def fitted_key(g, kind, inp):  # a regress network leaves the reference molecules where umap put them
        return f"{g}/umap" if kind == "regress" else f"{g}/{kind}[{inp}]"

    lines = []
    for g in graphs:
        u = f"{g}/umap"
        transformed = bool(results[u]["placed"]["scaffold"])
        for inp in inputs:
            if "encoder" in kinds:
                e = f"{g}/encoder[{inp}]"
                lines.append(f"- `{g}` graph, encoder[{inp}] minus umap, fitted molecules: {gap(e, 'fitted', u, 'fitted')}")
                lines.append(f"- `{g}` graph, encoder[{inp}] placed minus fitted: {gap(e, 'placed', e, 'fitted')}")
            if "regress" in kinds:
                p = f"{g}/regress[{inp}]"
                lines.append(
                    f"- `{g}` graph, regress[{inp}] placed minus umap's fitted molecules: {gap(p, 'placed', u, 'fitted')}; "
                    f"median fit error {np.mean(fit_error[p]['train']):.2f}x the 15th-neighbour distance, "
                    f"{np.mean(fit_error[p]['unseen']):.2f}x on unseen reference molecules"
                )
                if transformed:
                    lines.append(f"- `{g}` graph, regress[{inp}] minus UMAP.transform, placed molecules: {gap(p, 'placed', u, 'placed')}")
        if set(INPUTS) <= set(inputs):
            for kind in kinds:
                a, b = f"{g}/{kind}[ecfp]", f"{g}/{kind}[molformer]"
                lines.append(f"- `{g}` graph, {kind}, ECFP minus MoLFormer input, placed molecules: {gap(a, 'placed', b, 'placed')}")
    if "molformer" in graphs and "intersection" in graphs:
        lines.append("")
        lines.append(
            f"Pre-registered: intersection preferred if scaffold >= {SCAFFOLD_GAIN}x the MoLFormer graph's and "
            f"property R²@15 at most {PROP_LOSS} lower, same kind and input, on fitted and placed molecules."
        )
        for kind in kinds:
            for inp in inputs:
                ok_all, parts = True, []
                for split in SPLITS:
                    ki = fitted_key("intersection", kind, inp) if split == "fitted" else f"intersection/{kind}[{inp}]"
                    km = fitted_key("molformer", kind, inp) if split == "fitted" else f"molformer/{kind}[{inp}]"
                    si, sm = m(ki, split, "scaffold"), m(km, split, "scaffold")
                    pi, pm = m(ki, split, "prop_r2@15"), m(km, split, "prop_r2@15")
                    ok = si >= SCAFFOLD_GAIN * sm and pi >= pm - PROP_LOSS
                    ok_all &= ok
                    parts.append(f"{split}: scaffold {si / sm:.2f}x, property {pi - pm:+.3f}")
                lines.append(f"- {kind}[{inp}]: {'PASS' if ok_all else 'FAIL'} ({'; '.join(parts)})")
    return lines


def _table(rows_keys, results, split, refs):
    head = "| map | " + " | ".join(METRICS) + " |\n|---|" + "---|" * len(METRICS) + "\n"
    rows = [f"| {name} | " + " | ".join(f"{v[m]:.3f}" for m in METRICS) + " |" for name, v in refs.items()]
    for key in rows_keys:
        if not results[key][split][METRICS[0]]:
            continue
        cells = []
        for m in METRICS:
            mean, sd = _mean_sd(results[key][split][m])
            cells.append(f"{mean:.3f} ± {sd:.3f}" if len(results[key][split][m]) > 1 else f"{mean:.3f}")
        rows.append(f"| {key} | " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def report_md(slug, meta, refs, results, novelty, lines):
    keys = list(results)
    nov_head = "| map | " + " | ".join(NOVELTY) + " |\n|---|" + "---|" * len(NOVELTY) + "\n"
    nov_rows = []
    for key, vals in novelty.items():
        if vals[NOVELTY[0]]:
            nov_rows.append(f"| {key} | " + " | ".join(f"{np.mean(vals[c]):.3f}" for c in NOVELTY) + " |")
    return (
        f"# Pilot stages 2 and 3: encoder and placement ({slug})\n\n"
        f"{meta['n']:,} of {meta['total']:,} molecules: {meta['reference']:,} reference, "
        f"{meta['heldout']:,} held out; {meta['queries']:,} fitted queries. Networks: {meta['steps']:,} steps "
        f"(regress {meta['regress_steps']:,}) of {meta['batch']:,}, {meta['repeats']} repeat(s), on {meta['device']}. umap-learn {meta['umap']}, "
        f"{meta['minutes']:.0f} min.\n\n"
        "Neighbours are always reference molecules. `umap` rows are umap-learn's own layout of the graph "
        "(held-out molecules placed with `UMAP.transform`, single-source graphs only); `encoder[input]` rows "
        "are a network trained on the graph, drawing its own map; `regress[input]` rows are a network trained "
        "to reproduce the `umap` layout, placing held-out molecules onto it (its fitted molecules are the "
        "`umap` row's). Decision-relevant: `prop_r2@15`, `scaffold`.\n\n"
        "## Fitted molecules (reference molecules on the map)\n\n"
        + _table(keys, results, "fitted", refs["fitted"])
        + "\n## Placed molecules (held out, placed onto the map)\n\n"
        + _table(keys, results, "placed", refs["placed"])
        + "\n## Novelty flag (placed molecules)\n\n"
        "Spearman correlations of local novelty (from the 15 drawn neighbours) with global novelty "
        "(nearest reference molecule anywhere) and with the placement error; `error_ratio_top10` is the "
        "mean error of the 10% most novel by the local flag over the rest's.\n\n"
        + nov_head
        + "\n".join(nov_rows)
        + "\n\n## Findings\n\n"
        + "\n".join(lines)
        + "\n"
    )


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=200_000, help="subsample size, as stage 1 (default 200k)")
    ap.add_argument("--queries", type=int, default=20_000, help="fitted molecules scored (default 20k)")
    ap.add_argument("--heldout", type=int, default=20_000, help="molecules held out and placed (default 20k)")
    ap.add_argument("--graphs", nargs="+", default=["molformer", "intersection"], choices=GRAPHS)
    ap.add_argument("--inputs", nargs="+", default=list(INPUTS), choices=INPUTS)
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    ap.add_argument("--repeats", type=int, default=2, help="networks trained per graph, kind and input (default 2)")
    ap.add_argument("--steps", type=int, default=50_000, help="training steps of an encoder (default 50k)")
    ap.add_argument("--regress-steps", type=int, default=10_000, help="training steps of a regress network (default 10k)")
    ap.add_argument("--batch", type=int, default=8192, help="edges (encoder) or molecules (regress) per step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--neg-rate", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="seed of the subsample, as stage 1")
    ap.add_argument("--cpus", type=int, default=data._workers())
    ap.add_argument("--chunk", type=int, default=500, help="queries per block in the exact neighbour search")
    args = ap.parse_args(argv)

    import torch
    import umap

    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("  no GPU: encoders train on CPU, which is slow at the default size", flush=True)
    slug = args.dataset
    sub, total, ecfp, mf, props, scaffold, _ = load_subsample(slug, args.n, args.seed)
    n = len(sub)
    queries = np.sort(np.random.default_rng(args.seed + 1).choice(n, min(args.queries, n), replace=False))
    rest = np.setdiff1d(np.arange(n), queries)
    if args.heldout > len(rest):
        raise SystemExit(f"--heldout {args.heldout} exceeds the {len(rest)} molecules outside the queries")
    held = np.sort(np.random.default_rng(args.seed + 2).choice(rest, args.heldout, replace=False))
    ref = np.setdiff1d(np.arange(n), held)
    words = np.ascontiguousarray(np.packbits(ecfp, axis=1)).view(np.uint64)
    print(
        f"== {slug}: {n:,} of {total:,} molecules, {len(ref):,} reference, {len(held):,} held out, "
        f"{len(queries):,} fitted queries; graphs {args.graphs}, inputs {args.inputs}, {args.repeats} repeat(s), "
        f"{device}, {args.cpus} cores",
        flush=True,
    )

    t0 = time.time()
    reference = Reference(ref, ecfp, mf)
    scorers = {
        "fitted": Scorer(reference, queries, ecfp, mf, words, props, scaffold, args.chunk),
        "placed": Scorer(reference, held, ecfp, mf, words, props, scaffold, args.chunk),
    }
    del reference
    print(f"  exact Tanimoto and cosine neighbours of both query sets in {time.time() - t0:.0f}s", flush=True)
    refs = {
        split: {
            "ECFP4 Tanimoto, 2048-D (ceiling)": sc.metrics(sc.ecfp_nb, sc.ecfp_r15),
            "MoLFormer cosine, 768-D (ceiling)": sc.metrics(sc.mf_nb, sc.mf_r15),
        }
        for split, sc in scorers.items()
    }

    graphs = build_graphs(args.graphs, ref, held, ecfp, mf, args.cpus)
    keys = [f"{g}/{m}" for g in args.graphs for m in ("umap", *(f"{k}[{i}]" for k in args.kinds for i in args.inputs))]
    results = {k: {s: {m: [] for m in METRICS} for s in SPLITS} for k in keys}
    novelty = {k: {c: [] for c in NOVELTY} for k in keys}
    positions = {"subsample": sub, "reference": ref, "heldout": held, "queries": queries}
    pos_path = data.cache_dir() / f"{slug}_pilot_encoder.npz"

    def score(key, pos, tag, splits=SPLITS):
        for split, sc in scorers.items():
            if split not in splits or np.isnan(pos[sc.q]).any():
                continue
            nb, d = sc.map_neighbours(pos)
            vals = sc.metrics(nb, d[:, K - 1])
            for m in METRICS:
                results[key][split][m].append(vals[m])
            print(f"    {tag:34s} {split:6s} " + "  ".join(f"{m} {vals[m]:.3f}" for m in METRICS), flush=True)
            if split == "placed":
                for c, v in sc.novelty(nb).items():
                    novelty[key][c].append(v)
        positions[tag.replace("/", "_").replace("[", "_").replace("]", "").replace(" ", "_")] = pos

    for g, (graph, ref_pos, held_pos) in graphs.items():
        pos = np.full((n, 2), np.nan, np.float32)
        pos[ref] = ref_pos
        if held_pos is not None:
            pos[held] = held_pos
        score(f"{g}/umap", pos, f"{g}/umap")

    inputs_gpu, input_scale = {}, {}
    for inp in args.inputs:
        if inp == "molformer":  # unit-length rows have components near 0.04: standardise per feature
            mu, sd = mf[ref].mean(axis=0), np.maximum(mf[ref].std(axis=0), 1e-6)
            input_scale[inp] = (mu, sd)
            inputs_gpu[inp] = torch.as_tensor((mf - mu) / sd, dtype=torch.float32, device=device)
        else:
            input_scale[inp] = None
            inputs_gpu[inp] = torch.as_tensor(ecfp.astype(np.uint8), device=device)
    unseen = np.zeros(len(ref), bool)
    unseen[np.random.default_rng(args.seed + 3).choice(len(ref), max(len(ref) // 20, 1), replace=False)] = True
    fit_error = {k: {"train": [], "unseen": []} for k in keys}
    for g, (graph, ref_pos, _) in graphs.items():
        d15 = float(np.median(cKDTree(ref_pos).query(ref_pos[:: max(len(ref) // 20_000, 1)], k=K + 1)[0][:, K]))
        for kind in args.kinds:
            steps = args.steps if kind == "encoder" else args.regress_steps
            for inp in args.inputs:
                for r in range(args.repeats):
                    key = f"{g}/{kind}[{inp}]"
                    tag = f"{key} r{r}"
                    print(f"  training {tag}", flush=True)
                    rows = ref if kind == "encoder" else ref[~unseen]
                    net, scale = train_encoder(
                        inputs_gpu[inp], rows, mode=KINDS[kind], graph=graph, target=ref_pos[~unseen], device=device,
                        steps=steps, batch=args.batch, lr=args.lr, neg_rate=args.neg_rate, seed=r,
                        log_every=max(steps // 10, 1),
                    )
                    out = embed(net, inputs_gpu[inp], scale)
                    torch.save(
                        {"state_dict": net.state_dict(), "d_in": int(inputs_gpu[inp].shape[1]), "graph": g,
                         "input": inp, "kind": kind, "input_scale": input_scale[inp], "output_scale": scale},
                        data.cache_dir() / f"{slug}_{kind}_{g}_{inp}_r{r}.pt",
                    )
                    if kind == "regress":
                        err = np.linalg.norm(out[ref] - ref_pos, axis=1) / d15
                        for part, mask in (("train", ~unseen), ("unseen", unseen)):
                            fit_error[key][part].append(float(np.median(err[mask])))
                        print(
                            f"    median fit error {fit_error[key]['train'][-1]:.2f}x the 15th-neighbour distance "
                            f"(unseen reference molecules {fit_error[key]['unseen'][-1]:.2f}x)",
                            flush=True,
                        )
                        out[ref] = ref_pos
                        score(key, out, tag, splits=("placed",))
                    else:
                        score(key, out, tag)
                    del net
                    np.savez(pos_path, **positions)

    lines = summarise(results, fit_error, args.graphs, args.kinds, args.inputs)
    meta = {
        "dataset": slug, "n": n, "total": total, "reference": len(ref), "heldout": len(held),
        "queries": len(queries), "graphs": args.graphs, "inputs": args.inputs, "kinds": args.kinds,
        "repeats": args.repeats, "steps": args.steps, "regress_steps": args.regress_steps, "batch": args.batch, "lr": args.lr, "neg_rate": args.neg_rate, "seed": args.seed,
        "device": device if device == "cpu" else torch.cuda.get_device_name(0),
        "edges": {g: int(v[0].nnz) for g, v in graphs.items()},
        "umap": umap.__version__, "torch": torch.__version__, "minutes": (time.time() - t_start) / 60,
        "scaffold_gain": SCAFFOLD_GAIN, "prop_loss": PROP_LOSS,
    }
    out_dir = data.data_root() / "benchmark" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    md = report_md(slug, meta, refs, results, novelty, lines)
    (out_dir / "pilot_encoder.md").write_text(md)
    (out_dir / "pilot_encoder.json").write_text(
        json.dumps({"meta": meta, "references": refs, "results": results, "novelty": novelty, "fit_error": fit_error}, indent=2)
    )
    np.savez(pos_path, **positions)
    print("\n" + md, flush=True)
    print(f"report: {out_dir / 'pilot_encoder.md'}\npositions: {pos_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
