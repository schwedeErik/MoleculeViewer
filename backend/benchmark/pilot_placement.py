"""Pilot stage 3b: can a network place a researcher's molecules onto the map?

Follow-up to ``pilot_encoder`` (stages 2 and 3 of ``docs/reference_map_proposal_2026-12.md``).
There, encoders drew better maps than umap-learn but placed unseen molecules worse than
``UMAP.transform``: they partly memorise the molecules they are trained on. This pilot asks whether
that placement gap closes, and how local placement compares with placing on a server.

* More training data. Reference maps of ``--size`` 50k, 180k and 1M molecules (one Slurm array
  task each), drawn nested from one random subsample, so every size is scored on the same
  held-out molecules.
* Regularisation. Each encoder is trained ``plain`` (as in stage 2), ``reg`` (weight decay 1e-2,
  dropout 0.1) and ``reg+aug`` (``reg`` plus 20% input dropout: fingerprint bits or embedding
  features randomly zeroed). Each run is scored at its last step (``final``) and at its best
  validation score (``early``).
* Harder held-out molecules. Besides a ``random`` 20k, a ``scaffold`` split: about 20k molecules
  in whole Bemis–Murcko scaffold series (3 to 200 members, ring systems only) that are missing from
  the reference map, like a researcher's own series. Their scaffold share is zero by
  construction and is not reported.
* Placement baselines that need the reference data, that is a server: ``UMAP.transform`` (MoLFormer
  graph only); ``interp[space]``, the similarity-weighted mean map position of a molecule's 15
  nearest reference molecules in MoLFormer or ECFP space; and ``nearest[space]``, the map position
  of its single most similar reference molecule (which, unlike a mean, never lands between
  islands). ``interp`` and ``nearest`` work on any map, the encoder's own included, so network
  and server placement can be compared on the same map.

Two set-ups (``--config``): ``molformer`` (MoLFormer graph and input, the best placement in stage
2) and ``intersection`` (intersection graph, ECFP input: the best map in stage 2, and an input a
browser can compute with RDKit.js).

Validation uses 10k further held-out molecules and no properties: the share of a placed
molecule's 15 map neighbours that are among its 15 nearest reference molecules in the graph's own
space (MoLFormer for ``molformer``; the mean over MoLFormer and ECFP for ``intersection``). It picks
each run's ``early`` checkpoint and, by its mean over repeats, the variant the decision uses.

Pre-registered before the first run: local placement is good enough if, at the largest size and
for at least one set-up, the selected network's placement is within ``GAP_RANDOM`` property R²@15
of the best ``interp`` or ``nearest`` placement onto the same map on the random split, and within
``GAP_SCAFFOLD`` on the scaffold split, while its map (property R²@15 of the reference molecules)
is at most ``MAP_LOSS`` below umap-learn's map of the same graph. The last condition keeps an
undertrained checkpoint from passing because every placement onto its poor map is poor.

Run from ``backend/`` on a GPU node, one task per set-up and size:

    python -m benchmark.pilot_placement --dataset chembl_mf --config intersection --size 180000
    python -m benchmark.pilot_placement --dataset chembl_mf --summarise      # after all tasks

Smoke test (CPU, a few minutes):

    python -m benchmark.pilot_placement --dataset zinc250k --config molformer --n 8000 --size 3000 \\
        --fitted 800 --random 600 --scaffold 600 --val 400 --steps 300 --eval-every 100 --repeats 1

Writes ``data/benchmark/<slug>/pilot_placement/<config>_<size>.md`` and ``.json`` per task, and
``data/benchmark/<slug>/pilot_placement.md`` and ``.json`` from ``--summarise``.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np

from . import data
from .pilot_encoder import Scorer as _EncoderScorer
from .pilot_merged_graph import K, K_PROP, composition_seed, fit_umap, load_subsample, overlap

K_MAX = max(K, *K_PROP)
CONFIGS = {"molformer": ("molformer", "molformer"), "intersection": ("intersection", "ecfp")}  # graph, input
VARIANTS = {
    "plain": {"dropout": 0.0, "input_dropout": 0.0, "weight_decay": 0.0},
    "reg": {"dropout": 0.1, "input_dropout": 0.0, "weight_decay": 1e-2},
    "reg+aug": {"dropout": 0.1, "input_dropout": 0.2, "weight_decay": 1e-2},
}
CHECKPOINTS = ("final", "early")
SPLITS = ("random", "scaffold")
SERVER = ("interp[molformer]", "interp[ecfp]", "nearest[molformer]", "nearest[ecfp]")  # need the reference data
SERIES = (3, 200)  # scaffold series sizes eligible for the scaffold split
GAP_RANDOM = 0.03
GAP_SCAFFOLD = 0.05
MAP_LOSS = 0.01
SHOW = ("prop_r2@15", "prop_r2@100", "scaffold", "ecfp_rec", "mf_rec")
NOVELTY = ("local_vs_global", "local_vs_error", "global_vs_error", "error_ratio_top10")


# ---------------------------------------------------------------- exact neighbours on the GPU


def _r_block(reference, kind, q_chunk, device, requested):
    """``requested``, reduced only if it would not fit a quarter of the free GPU memory.

    Per block the loop holds a float copy of the block (only when the bits are uint8; a float32
    reference slice is a view), the similarity matrix, and for Tanimoto its denominator: with the
    default 65,536 and 2,048 queries that is about 1.6 GB, which fits the cluster's 16 GB V100s as
    well as its 32 GB ones. The default is deliberately fixed rather than scaled to the card,
    because the block size decides which equally-similar neighbours win a tie (about 0.8% of them
    on real fingerprints), and results should not depend on which GPU a task lands on.
    """
    import torch

    if device == "cpu" or not torch.cuda.is_available():
        return requested
    cast = reference.shape[1] * 4 if reference.dtype == torch.uint8 else 0
    per_row = cast + (8 if kind == "tanimoto" else 4) * q_chunk
    free = torch.cuda.mem_get_info()[0]
    return int(max(4096, min(requested, int(free * 0.25) // max(per_row, 1))))


def knn_torch(queries, reference, kind, k, self_col, device, q_chunk=2048, r_block=1 << 16):
    """k most similar reference rows per query (self excluded), as positions in ``reference``.

    ``queries`` is a numpy array; ``reference`` a tensor on ``device``: uint8 bits for ``tanimoto``,
    float32 unit rows for ``cosine``. Blocks over both; the reference block is sized to the free
    GPU memory, and the Tanimoto arithmetic is done in place, so the peak stays well under it.
    """
    import torch

    n_q, n_r = len(queries), len(reference)
    out_i = np.empty((n_q, k), np.int64)
    out_s = np.empty((n_q, k), np.float32)
    r_count = reference.sum(1, dtype=torch.float32) if kind == "tanimoto" else None
    block = _r_block(reference, kind, q_chunk, device, r_block)
    if block < min(r_block, n_r):
        print(f"      {kind} over {n_r:,} references in blocks of {block:,} (free GPU memory)", flush=True)
    for a in range(0, n_q, q_chunk):
        b = min(a + q_chunk, n_q)
        Q = torch.as_tensor(queries[a:b], device=device).float()
        q_count = Q.sum(1) if kind == "tanimoto" else None
        sc = torch.as_tensor(self_col[a:b], device=device)
        best_s = best_i = None
        for r0 in range(0, n_r, block):
            r1 = min(r0 + block, n_r)
            S = Q @ reference[r0:r1].float().T
            if kind == "tanimoto":
                denom = q_count[:, None] + r_count[None, r0:r1]
                denom.sub_(S).clamp_min_(1)
                S.div_(denom)
                del denom
            rows = torch.nonzero((sc >= r0) & (sc < r1)).flatten()
            if len(rows):
                S[rows, sc[rows] - r0] = -float("inf")
            s, i = torch.topk(S, min(k, r1 - r0), dim=1)
            i = i + r0
            if best_s is not None:
                s, i = torch.cat([best_s, s], 1), torch.cat([best_i, i], 1)
                s, j = torch.topk(s, k, dim=1)
                i = torch.gather(i, 1, j)
            best_s, best_i = s, i
        out_i[a:b] = best_i.cpu().numpy()
        out_s[a:b] = best_s.cpu().numpy()
    return out_i, out_s


class Scorer(_EncoderScorer):
    """The stage-2 metrics; neighbours searched with ``knn_torch`` and MoLFormer similarities kept."""

    def __init__(self, ref, queries, ecfp, ecfp_count, mf, words, props, scaffold, ref_tensors, device,
                 scaffold_metric=True):
        self.ref, self.q = ref, queries
        at = np.minimum(np.searchsorted(ref, queries), len(ref) - 1)
        self.self_col = np.where(ref[at] == queries, at, -1)  # -1: query is not a reference molecule
        bits_t, mf_t = ref_tensors
        i, s = knn_torch(ecfp[queries].view(np.uint8), bits_t, "tanimoto", K_MAX, self.self_col, device)
        self.ecfp_nb, self.ecfp_sim = ref[i], s
        i, s = knn_torch(mf[queries], mf_t, "cosine", K_MAX, self.self_col, device)
        self.mf_nb, self.mf_sim = ref[i], s
        self.ecfp_r15 = 1.0 - self.ecfp_sim[:, K - 1]
        self.mf_r15 = 1.0 - self.mf_sim[:, K - 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.z = (props - np.nanmean(props, axis=0)) / np.nanstd(props, axis=0)
        self.prop_ok = np.isfinite(self.z[queries]).all(axis=1)
        self.scaffold = scaffold
        rings = props[queries, data.PROPERTY_NAMES.index("rings")]
        self.scaf_ok = (scaffold[queries] >= 0) & (rings > 0) & scaffold_metric
        self.words, self.ecfp_count = words, ecfp_count

    def score(self, pos, novelty=False):
        """Metrics (and novelty) for these queries on a map with reference positions ``pos[ref]``."""
        nb, d = self.map_neighbours(pos)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            vals = self.metrics(nb, d[:, K - 1])
            if not self.scaf_ok.any():
                vals["scaffold"] = float("nan")
            nov = self.novelty(nb) if novelty else None
        return vals, nov, nb


def interpolate(pos, nb, sim):
    """Similarity-weighted mean map position of the K nearest reference molecules."""
    d = 1.0 - sim[:, :K].astype(np.float64)
    dd = d - d[:, :1]
    w = np.exp(-dd / (dd.mean(axis=1, keepdims=True) + 1e-6))
    return ((w[..., None] * pos[nb[:, :K]]).sum(axis=1) / w.sum(axis=1, keepdims=True)).astype(np.float32)


# ---------------------------------------------------------------- splits


def make_splits(n, scaffold, rings, args):
    """Scaffold series, random held-out, validation and a shuffled pool of reference molecules."""
    rng = np.random.default_rng(args.seed + 10)
    eligible = (scaffold >= 0) & (rings > 0)
    ids, counts = np.unique(scaffold[eligible], return_counts=True)
    keep = (counts >= SERIES[0]) & (counts <= SERIES[1])
    ids, counts = ids[keep], counts[keep]
    perm = rng.permutation(len(ids))
    take = np.searchsorted(np.cumsum(counts[perm]), args.scaffold) + 1
    series = ids[perm[:take]]
    scaffold_test = np.flatnonzero(eligible & np.isin(scaffold, series))
    pool = np.setdiff1d(np.arange(n), scaffold_test)
    random_test = np.sort(rng.choice(pool, args.random, replace=False))
    pool = np.setdiff1d(pool, random_test)
    val = np.sort(rng.choice(pool, args.val, replace=False))
    ref_pool = rng.permutation(np.setdiff1d(pool, val))
    return {"scaffold": scaffold_test, "random": random_test, "val": val}, ref_pool, len(series)


# ---------------------------------------------------------------- the network


def make_net(d_in, dropout, input_dropout):
    import torch.nn as nn

    layers = [nn.Dropout(input_dropout)] if input_dropout else []
    for a, b in ((d_in, 1024), (1024, 512), (512, 256)):
        layers += [nn.Linear(a, b), nn.GELU()] + ([nn.Dropout(dropout)] if dropout else [])
    layers.append(nn.Linear(256, 2))
    return nn.Sequential(*layers)


def forward(net, X, rows_t, batch=65536):
    import torch

    net.eval()
    with torch.no_grad():
        out = [net(X[rows_t[i : i + batch]].float()).cpu().numpy() for i in range(0, len(rows_t), batch)]
    net.train()
    return np.concatenate(out).astype(np.float32)


def train(X, ref, graph, variant, *, device, steps, batch, lr, neg_rate, seed, eval_every, evaluate):
    """UMAP's loss on ``graph`` (as ``pilot_encoder``), validated every ``eval_every`` steps.

    Returns the network (at its last step), the state dicts at the last and the best validation
    step, the best step and the validation curve.
    """
    import torch
    from umap.umap_ import find_ab_params

    cfg = VARIANTS[variant]
    a, b = (float(v) for v in find_ab_params(1.0, 0.1))
    coo = graph.tocoo()
    keep = coo.data >= coo.data.max() / 200.0
    heads = torch.as_tensor(ref[coo.row[keep]], dtype=torch.long, device=device)
    tails = torch.as_tensor(ref[coo.col[keep]], dtype=torch.long, device=device)
    cdf = torch.cumsum(torch.as_tensor(coo.data[keep], dtype=torch.float64, device=device), 0)

    torch.manual_seed(seed)
    net = make_net(X.shape[1], cfg["dropout"], cfg["input_dropout"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)

    def snapshot():
        return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    best, best_step, best_state, curve = -np.inf, 0, None, []
    t0, running, since = time.time(), 0.0, 0
    for step in range(1, steps + 1):
        e = torch.searchsorted(cdf, torch.rand(batch, device=device, dtype=torch.float64) * cdf[-1])
        e = e.clamp_max(len(cdf) - 1)
        zh = net(X[heads[e]].float())
        zt = net(X[tails[e]].float())
        neg = zt[torch.randint(0, batch, (batch * neg_rate,), device=device)]
        t_pos = a * ((zh - zt).pow(2).sum(1) + 1e-6).pow(b)
        t_neg = a * ((zh.repeat(neg_rate, 1) - neg).pow(2).sum(1) + 1e-6).pow(b)
        loss = torch.log1p(t_pos).mean() + neg_rate * (torch.log1p(t_neg) - torch.log(t_neg)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running += float(loss.detach())
        since += 1
        if step % eval_every == 0 or step == steps:
            score = evaluate(net)
            curve.append([step, score])
            if score > best:
                best, best_step, best_state = score, step, snapshot()
            print(
                f"      step {step:6d}/{steps}  loss {running / since:.4f}  validation {score:.4f}"
                f"{'  *' if best_step == step else ''}  {time.time() - t0:5.0f}s",
                flush=True,
            )
            running, since = 0.0, 0
    return net, snapshot(), best_state, best_step, curve


# ---------------------------------------------------------------- results


def add(store, keys, vals):
    d = store
    for key in keys:
        d = d.setdefault(key, {})
    for m, v in vals.items():
        d.setdefault(m, []).append(v)


def mean(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def best_of(*values):
    finite = [v for v in values if np.isfinite(v)]
    return max(finite) if finite else float("nan")


def fmt(values):
    vals = [v for v in (values or []) if v is not None and np.isfinite(v)]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}"


def task_summary(res):
    """The numbers the decision and the summary use, from one task's results."""
    out = {"selected": res["selected"]}
    sel = f"encoder[{res['selected']}/early]"
    maps = res["results"]
    for split in SPLITS:
        def p(map_key, placement):
            return mean(maps.get(map_key, {}).get("placed", {}).get(placement, {}).get(split, {}).get("prop_r2@15", []))

        out[split] = {
            "transform": p("umap", "own"),
            "server_umap": best_of(*(p("umap", x) for x in SERVER)),
            "network": p(sel, "own"),
            "server_encoder": best_of(*(p(sel, x) for x in SERVER)),
        }
        out[split]["gap"] = out[split]["server_encoder"] - out[split]["network"]
    out["fitted_umap"] = mean(maps["umap"]["fitted"]["prop_r2@15"])
    out["fitted_encoder"] = mean(maps[sel]["fitted"]["prop_r2@15"])
    out["fitted_umap_scaffold"] = mean(maps["umap"]["fitted"]["scaffold"])
    out["fitted_encoder_scaffold"] = mean(maps[sel]["fitted"]["scaffold"])
    return out


def task_md(res):
    meta, maps = res["meta"], res["results"]
    head = "| map | placement | " + " | ".join(SHOW) + " |\n|---|---|" + "---|" * len(SHOW) + "\n"
    lines = [
        f"# Placement pilot: `{meta['config']}` set-up, {meta['size']:,} reference molecules ({meta['dataset']})",
        "",
        f"Graph `{meta['graph']}`, input `{meta['input']}`. Held out: {meta['n_random']:,} random, "
        f"{meta['n_scaffold']:,} in {meta['n_series']:,} scaffold series, {meta['n_val']:,} validation; "
        f"{meta['n_fitted']:,} reference molecules scored. {meta['steps']:,} steps of {meta['batch']:,} edges, "
        f"{meta['repeats']} repeat(s), on {meta['device']}; {meta['minutes']:.0f} min.",
        "",
        "## Validation",
        "",
        "| variant | best validation (step) | at the last step |",
        "|---|---|---|",
    ]
    for v, runs in res["validation"].items():
        best = ", ".join(f"{r['best']:.4f} ({r['best_step']:,})" for r in runs)
        last = ", ".join(f"{r['final']:.4f}" for r in runs)
        lines.append(f"| {v} | {best} | {last} |")
    lines += ["", f"Selected by mean best validation: **{res['selected']}**.", "", "## Map quality (reference molecules)", ""]
    lines.append(head.replace("| placement ", "").replace("|---|---|", "|---|", 1).rstrip("\n"))
    for name, v in res["references"]["fitted"].items():
        lines.append(f"| {name} | " + " | ".join(f"{v[m]:.3f}" for m in SHOW) + " |")
    for key, m in maps.items():
        lines.append(f"| {key} | " + " | ".join(fmt(m["fitted"].get(x)) for x in SHOW) + " |")
    for split, title in (("random", "random held-out molecules"), ("scaffold", "scaffold series missing from the map")):
        lines += ["", f"## Placement: {title}", "", head.rstrip("\n")]
        for name, v in res["references"][split].items():
            lines.append(f"| {name} | — | " + " | ".join("—" if not np.isfinite(v[m]) else f"{v[m]:.3f}" for m in SHOW) + " |")
        for key, m in maps.items():
            for placement, splits in m.get("placed", {}).items():
                if split in splits:
                    lines.append(f"| {key} | {placement} | " + " | ".join(fmt(splits[split].get(x)) for x in SHOW) + " |")
    lines += ["", "## Novelty flag", "", "| map | placement | split | " + " | ".join(NOVELTY) + " |",
              "|---|---|---|" + "---|" * len(NOVELTY)]
    for key, m in maps.items():
        for placement, splits in m.get("novelty", {}).items():
            for split, vals in splits.items():
                lines.append(f"| {key} | {placement} | {split} | " + " | ".join(fmt(vals.get(c)) for c in NOVELTY) + " |")
    s = task_summary(res)
    lines += ["", "## Gap", ""]
    for split in SPLITS:
        lines.append(
            f"- {split}: network {s[split]['network']:.3f}, best server placement onto the same map "
            f"{s[split]['server_encoder']:.3f} (gap {s[split]['gap']:+.3f}); on the umap-learn map: transform "
            f"{s[split]['transform']:.3f}, best other server placement {s[split]['server_umap']:.3f}"
        )
    return "\n".join(lines) + "\n"


def summarise(slug):
    folder = data.data_root() / "benchmark" / slug / "pilot_placement"
    tasks = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    if not tasks:
        raise SystemExit(f"no task results in {folder}")
    rows = {}
    for t in tasks:
        rows.setdefault(t["meta"]["config"], []).append((t["meta"]["size"], task_summary(t)))
    lines = [
        f"# Placement pilot summary ({slug})",
        "",
        "Property R²@15 of placed molecules. `network`: the variant picked by validation, early-stopped. "
        "`server`: the best of interpolation and nearest-molecule placement, in MoLFormer or ECFP space, onto "
        "the same map (needs the reference data, i.e. a server). Gap = server − network.",
        "",
    ]
    decision = []
    for config, entries in rows.items():
        entries.sort(key=lambda e: e[0])
        graph, inp = CONFIGS[config]
        lines += [f"## `{config}` set-up (graph `{graph}`, input `{inp}`)", ""]
        lines += ["| size | variant | map: umap / encoder (property, scaffold) | "
                  "random: transform, server on umap | random: network, server, gap | "
                  "scaffold: transform, server on umap | scaffold: network, server, gap |",
                  "|---|---|---|---|---|---|---|"]
        for size, s in entries:
            def cell(split, keys):
                return ", ".join("—" if not np.isfinite(s[split][k]) else f"{s[split][k]:.3f}" for k in keys)

            lines.append(
                f"| {size:,} | {s['selected']} | {s['fitted_umap']:.3f}, {s['fitted_umap_scaffold']:.3f} / "
                f"{s['fitted_encoder']:.3f}, {s['fitted_encoder_scaffold']:.3f} | "
                f"{cell('random', ('transform', 'server_umap'))} | "
                f"{cell('random', ('network', 'server_encoder'))}, {s['random']['gap']:+.3f} | "
                f"{cell('scaffold', ('transform', 'server_umap'))} | "
                f"{cell('scaffold', ('network', 'server_encoder'))}, {s['scaffold']['gap']:+.3f} |"
            )
        size, s = entries[-1]
        map_change = s["fitted_encoder"] - s["fitted_umap"]
        ok = s["random"]["gap"] <= GAP_RANDOM and s["scaffold"]["gap"] <= GAP_SCAFFOLD and map_change >= -MAP_LOSS
        decision.append(ok)
        lines += ["", f"At {size:,}: random gap {s['random']['gap']:+.3f} (≤ {GAP_RANDOM}), scaffold gap "
                  f"{s['scaffold']['gap']:+.3f} (≤ {GAP_SCAFFOLD}), encoder map minus umap-learn map "
                  f"{map_change:+.3f} (≥ −{MAP_LOSS}): {'PASS' if ok else 'FAIL'}.", ""]
    sizes = sorted({t["meta"]["size"] for t in tasks})
    lines += [
        "## Decision",
        "",
        f"Pre-registered: local placement is good enough if, at the largest size ({sizes[-1]:,}) and for at "
        f"least one set-up, the gap is at most {GAP_RANDOM} on the random split and {GAP_SCAFFOLD} on the "
        f"scaffold split, and the encoder's map is at most {MAP_LOSS} below umap-learn's. "
        f"**{'GO' if any(decision) else 'NO-GO'}.**",
        "",
    ]
    md = "\n".join(lines)
    out = data.data_root() / "benchmark" / slug
    (out / "pilot_placement.md").write_text(md)
    (out / "pilot_placement.json").write_text(
        json.dumps({c: [[size, s] for size, s in e] for c, e in rows.items()}, indent=2)
    )
    print(md)
    print(f"report: {out / 'pilot_placement.md'}")
    return 0


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--summarise", action="store_true", help="merge the finished tasks into one report")
    ap.add_argument("--config", choices=CONFIGS)
    ap.add_argument("--size", type=int, help="reference molecules on the map")
    ap.add_argument("--n", type=int, default=1_100_000, help="subsample all splits come from (default 1.1M)")
    ap.add_argument("--fitted", type=int, default=20_000, help="reference molecules scored (default 20k)")
    ap.add_argument("--random", type=int, default=20_000, help="random held-out molecules (default 20k)")
    ap.add_argument("--scaffold", type=int, default=20_000, help="molecules in held-out scaffold series (default ~20k)")
    ap.add_argument("--val", type=int, default=10_000, help="validation molecules (default 10k)")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--steps", type=int, default=50_000)
    ap.add_argument("--eval-every", type=int, default=2_500)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--neg-rate", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpus", type=int, default=data._workers())
    args = ap.parse_args(argv)
    if args.summarise:
        return summarise(args.dataset)
    if args.config is None or args.size is None:
        ap.error("--config and --size are needed unless --summarise")

    import torch
    import umap

    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    slug, (graph_name, input_name) = args.dataset, CONFIGS[args.config]
    sub, total, ecfp, mf, props, scaffold, _ = load_subsample(slug, args.n, args.seed)
    n = len(sub)
    rings = props[:, data.PROPERTY_NAMES.index("rings")]
    held, ref_pool, n_series = make_splits(n, scaffold, rings, args)
    if args.size > len(ref_pool):
        raise SystemExit(f"--size {args.size:,} exceeds the {len(ref_pool):,} molecules left for reference")
    ref = np.sort(ref_pool[: args.size])
    fitted = np.sort(ref_pool[: min(args.fitted, args.size)])  # the same molecules at every size
    print(
        f"== {slug} `{args.config}`: {args.size:,} reference of {n:,} ({total:,} in the dataset); held out "
        f"{len(held['random']):,} random, {len(held['scaffold']):,} in {n_series:,} scaffold series, "
        f"{len(held['val']):,} validation; {device}, {args.cpus} cores",
        flush=True,
    )

    t0 = time.time()
    words = np.ascontiguousarray(np.packbits(ecfp, axis=1)).view(np.uint64)
    ecfp_count = ecfp.sum(axis=1)
    ref_tensors = (
        torch.as_tensor(ecfp[ref].view(np.uint8), device=device),
        torch.as_tensor(mf[ref], device=device),
    )
    common = (ecfp, ecfp_count, mf, words, props, scaffold, ref_tensors, device)
    scorers = {
        "fitted": Scorer(ref, fitted, *common),
        "val": Scorer(ref, held["val"], *common),
        "random": Scorer(ref, held["random"], *common),
        "scaffold": Scorer(ref, held["scaffold"], *common, scaffold_metric=False),
    }
    del ref_tensors, common
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"  exact Tanimoto and cosine neighbours of {sum(len(s.q) for s in scorers.values()):,} molecules "
          f"in {time.time() - t0:.0f}s", flush=True)
    references = {}
    for split in ("fitted", *SPLITS):
        sc = scorers[split]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            references[split] = {
                "ECFP4 Tanimoto, 2048-D (ceiling)": sc.metrics(sc.ecfp_nb, sc.ecfp_r15),
                "MoLFormer cosine, 768-D (ceiling)": sc.metrics(sc.mf_nb, sc.mf_r15),
            }
            if split == "scaffold":
                for v in references[split].values():
                    v["scaffold"] = float("nan")

    # ---- umap-learn's layout of the graph, and server-side placement onto it
    t0 = time.time()
    if graph_name == "molformer":
        model = fit_umap(mf[ref], "euclidean", args.cpus)
        transformed = {s: np.asarray(model.transform(mf[held[s]]), dtype=np.float32) for s in SPLITS}
    else:
        a, b = fit_umap(mf[ref], "euclidean", args.cpus), fit_umap(ecfp[ref], "jaccard", args.cpus)
        with composition_seed(1000):
            model = a * b
        del a, b
        transformed = None
    graph = model.graph_.tocsr()
    pos_umap = np.full((n, 2), np.nan, np.float32)
    pos_umap[ref] = model.embedding_
    del model
    print(f"  umap-learn on the `{graph_name}` graph in {time.time() - t0:.0f}s ({graph.nnz:,} edges)", flush=True)

    results = {}

    def score_map(key, pos, own=None):
        vals, _, _ = scorers["fitted"].score(pos)
        add(results, (key, "fitted"), vals)
        line = [f"fitted {vals['prop_r2@15']:.3f}/{vals['scaffold']:.3f}"]
        for split in SPLITS:
            sc = scorers[split]
            places = {"own": own[split]} if own is not None else {}  # UMAP.transform or the network
            for space, nb, sim in (("molformer", sc.mf_nb, sc.mf_sim), ("ecfp", sc.ecfp_nb, sc.ecfp_sim)):
                places[f"interp[{space}]"] = interpolate(pos, nb, sim)
                places[f"nearest[{space}]"] = pos[nb[:, 0]]
            for placement, xy in places.items():
                p = pos.copy()
                p[sc.q] = xy
                vals, nov, _ = sc.score(p, novelty=True)
                add(results, (key, "placed", placement, split), vals)
                add(results, (key, "novelty", placement, split), nov)
                line.append(f"{split}/{placement} {vals['prop_r2@15']:.3f}")
        print(f"    {key:28s} " + "  ".join(line), flush=True)

    score_map("umap", pos_umap, transformed)

    # ---- networks
    if input_name == "molformer":
        mu, sd = mf[ref].mean(axis=0), np.maximum(mf[ref].std(axis=0), 1e-6)
        X = torch.as_tensor((mf - mu) / sd, dtype=torch.float32, device=device)
    else:
        X = torch.as_tensor(ecfp.view(np.uint8), device=device)
    val_rows = np.concatenate([ref, held["val"]])
    val_rows_t = torch.as_tensor(val_rows, device=device)
    all_rows = np.concatenate([ref, held["random"], held["scaffold"]])
    all_rows_t = torch.as_tensor(all_rows, device=device)
    vsc = scorers["val"]

    def evaluate(net):
        pos = np.full((n, 2), np.nan, np.float32)
        pos[val_rows] = forward(net, X, val_rows_t)
        nb, _ = vsc.map_neighbours(pos)
        mf_rec = overlap(nb[:, :K], vsc.mf_nb[:, :K])
        return mf_rec if graph_name == "molformer" else 0.5 * (mf_rec + overlap(nb[:, :K], vsc.ecfp_nb[:, :K]))

    validation = {}
    curves = {}
    for variant in args.variants:
        for r in range(args.repeats):
            print(f"  training {variant} r{r}", flush=True)
            net, final_state, best_state, best_step, curve = train(
                X, ref, graph, variant, device=device, steps=args.steps, batch=args.batch, lr=args.lr,
                neg_rate=args.neg_rate, seed=r, eval_every=args.eval_every, evaluate=evaluate,
            )
            validation.setdefault(variant, []).append(
                {"best": max(c[1] for c in curve), "best_step": best_step, "final": curve[-1][1]}
            )
            curves.setdefault(variant, []).append(curve)
            for ckpt, state in (("final", final_state), ("early", best_state)):
                net.load_state_dict(state)
                pos = np.full((n, 2), np.nan, np.float32)
                pos[all_rows] = forward(net, X, all_rows_t)
                own = {s: pos[held[s]] for s in SPLITS}
                score_map(f"encoder[{variant}/{ckpt}]", pos, own)
            torch.save(
                {"state_dict": best_state, "variant": variant, "config": args.config, "size": args.size,
                 "best_step": best_step, "input_scale": (mu, sd) if input_name == "molformer" else None},
                data.cache_dir() / f"{slug}_placement_{args.config}_{args.size}_{variant}_r{r}.pt",
            )
            del net

    selected = max(validation, key=lambda v: np.mean([r["best"] for r in validation[v]]))
    meta = {
        "dataset": slug, "config": args.config, "graph": graph_name, "input": input_name, "size": args.size,
        "n": n, "total": total, "n_random": len(held["random"]), "n_scaffold": len(held["scaffold"]),
        "n_series": n_series, "n_val": len(held["val"]), "n_fitted": len(fitted), "variants": args.variants,
        "repeats": args.repeats, "steps": args.steps, "eval_every": args.eval_every, "batch": args.batch,
        "lr": args.lr, "neg_rate": args.neg_rate, "seed": args.seed, "edges": int(graph.nnz),
        "device": device if device == "cpu" else torch.cuda.get_device_name(0), "umap": umap.__version__,
        "torch": torch.__version__, "minutes": (time.time() - t_start) / 60,
        "gap_random": GAP_RANDOM, "gap_scaffold": GAP_SCAFFOLD, "map_loss": MAP_LOSS,
    }
    res = {"meta": meta, "references": references, "results": results, "validation": validation,
           "curves": curves, "selected": selected}
    folder = data.data_root() / "benchmark" / slug / "pilot_placement"
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{args.config}_{args.size}"
    stem.with_suffix(".json").write_text(json.dumps(res, indent=2))
    md = task_md(res)
    stem.with_suffix(".md").write_text(md)
    print("\n" + md, flush=True)
    print(f"report: {stem.with_suffix('.md')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
