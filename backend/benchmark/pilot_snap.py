"""Pilot stage 3c: a network finds the region, the browser snaps to the most similar molecule.

Follow-up to ``pilot_placement`` (stage 3b of ``docs/reference_map_proposal_2026-12.md``). There,
a network placed unseen molecules 0.05 to 0.22 property R² worse than the best server placement,
and the best server placement was the simplest: put a molecule on its most similar reference
molecule. The 1M networks were also undertrained (13 to 20 passes per edge). This pilot tests:

* Longer training. Each network gets as many edge samples as umap-learn's 200 epochs of the
  same graph (``--epochs``): 200 times the graph's summed edge weight over the largest weight.
* A bigger network. ``mlp`` is the stage-2 network (2.8M parameters with ECFP input); ``resmlp``
  has 4 residual blocks of width 1024 with layer norm (about 10M). Mixed precision on the GPU.
* Snapping, the placement a browser can do. The network puts a molecule at a point p. The
  browser loads the reference molecules within a radius r of p (map tiles) and snaps the molecule
  onto the one with the highest ECFP4 Tanimoto similarity, which RDKit.js can compute. r is set
  per map so that the median ball holds ``M`` molecules (``--snap-m``: 100, 1k, 10k, 100k), and M
  times 256 bytes of packed fingerprint is the download. The snap is exact: the most similar
  molecule inside the ball is found among the 1,000 most similar overall, or by brute force over
  the ball when none of those is inside.

Splits, subsample and set-ups are those of stage 3b (same ``--seed`` and sizes), so the numbers
compare directly. Two stages, because umap-learn's intersection graph of 1M molecules takes about
4 h on 16 cores:

* ``--stage graph`` (CPU): umap-learn on the reference molecules; caches the graph, its layout
  and ``UMAP.transform`` placements in ``data/benchmark/cache/<slug>_snap_graph_<config>_<size>.npz``
* ``--stage train`` (GPU): one architecture (``--arch``) on a cached graph, ``--variants`` plain
  and reg+aug, scored as in stage 3b plus the snap

Pre-registered before the first run: the browser design is good enough if, at the largest size
and for at least one set-up and architecture, snapping with a median download of ``M_DECIDE``
molecules reaches within ``GAP_RANDOM`` property R²@15 of the best server placement on any map of
that set-up and size (``UMAP.transform``, or the nearest molecule by MoLFormer or ECFP, on the
umap-learn map or the encoder's) on the random split, and within ``GAP_SCAFFOLD`` on the scaffold
split. The network is the variant picked by validation, at its best validation step.

Run from ``backend/``:

    python -m benchmark.pilot_snap --dataset chembl_mf --stage graph --config intersection --size 1000000
    python -m benchmark.pilot_snap --dataset chembl_mf --stage train --config intersection --size 1000000 --arch resmlp
    python -m benchmark.pilot_snap --dataset chembl_mf --summarise

Smoke test (CPU, a few minutes per command):

    python -m benchmark.pilot_snap --dataset zinc250k --stage graph --config molformer --n 8000 --size 3000 \\
        --fitted 800 --random 600 --scaffold 600 --val 400
    python -m benchmark.pilot_snap --dataset zinc250k --stage train --config molformer --n 8000 --size 3000 \\
        --fitted 800 --random 600 --scaffold 600 --val 400 --arch resmlp --steps 200 --batch 512 --snap-m 10 100 1000

Writes ``data/benchmark/<slug>/pilot_snap/<config>_<size>_<arch>.md`` and ``.json`` per training
task, and ``data/benchmark/<slug>/pilot_snap.md`` from ``--summarise``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from . import data
from .pilot_merged_graph import K, composition_seed, fit_umap, load_subsample, overlap
from .pilot_placement import (
    CONFIGS, SPLITS, VARIANTS, Scorer, add, fmt, forward, knn_torch, make_net, make_splits, mean,
)

ARCHS = ("mlp", "resmlp")
K_SNAP = 1000
M_DECIDE = 10_000
GAP_RANDOM = 0.03
GAP_SCAFFOLD = 0.05
FP_BYTES = 256  # one packed 2048-bit ECFP4
SHOW = ("prop_r2@15", "prop_r2@100", "scaffold", "ecfp_rec", "mf_rec")
SERVER = ("transform", "nearest[molformer]", "nearest[ecfp]")


def graph_path(slug, config, size):
    return data.cache_dir() / f"{slug}_snap_graph_{config}_{size}.npz"


def setup(args):
    """Subsample and splits exactly as stage 3b."""
    sub, total, ecfp, mf, props, scaffold, _ = load_subsample(args.dataset, args.n, args.seed)
    n = len(sub)
    rings = props[:, data.PROPERTY_NAMES.index("rings")]
    held, ref_pool, n_series = make_splits(n, scaffold, rings, args)
    if args.size > len(ref_pool):
        raise SystemExit(f"--size {args.size:,} exceeds the {len(ref_pool):,} molecules left for reference")
    ref = np.sort(ref_pool[: args.size])
    fitted = np.sort(ref_pool[: min(args.fitted, args.size)])
    return dict(sub=sub, total=total, ecfp=ecfp, mf=mf, props=props, scaffold=scaffold, n=n, held=held,
                n_series=n_series, ref=ref, fitted=fitted)


# ---------------------------------------------------------------- stage graph


def stage_graph(args):
    t0 = time.time()
    s = setup(args)
    graph_name = CONFIGS[args.config][0]
    ref, mf, ecfp, held = s["ref"], s["mf"], s["ecfp"], s["held"]
    print(f"== {args.dataset} `{args.config}` graph on {len(ref):,} reference molecules, {args.cpus} cores", flush=True)
    out = {}
    if graph_name == "molformer":
        model = fit_umap(mf[ref], "euclidean", args.cpus)
        for split in SPLITS:
            out[f"transform_{split}"] = np.asarray(model.transform(mf[held[split]]), dtype=np.float32)
    else:
        a = fit_umap(mf[ref], "euclidean", args.cpus)
        print(f"  MoLFormer fit in {time.time() - t0:.0f}s", flush=True)
        b = fit_umap(ecfp[ref], "jaccard", args.cpus)
        print(f"  ECFP fit in {time.time() - t0:.0f}s", flush=True)
        with composition_seed(1000):
            model = a * b
        del a, b
    g = model.graph_.tocsr().astype(np.float32)
    import umap

    path = graph_path(args.dataset, args.config, args.size)
    np.savez(
        path, ref=ref, layout=np.asarray(model.embedding_, dtype=np.float32), data=g.data, indices=g.indices,
        indptr=g.indptr, shape=np.array(g.shape), umap=np.array(umap.__version__),
        seconds=np.array(time.time() - t0), **out,
    )
    print(f"  {g.nnz:,} edges in {time.time() - t0:.0f}s -> {path}", flush=True)
    return 0


def load_graph(args, ref):
    path = graph_path(args.dataset, args.config, args.size)
    if not path.exists():
        raise SystemExit(f"{path} is missing: run --stage graph first")
    z = np.load(path)
    if not np.array_equal(z["ref"], ref):
        raise SystemExit(f"{path} was built on other reference molecules (other --n, --seed or split sizes)")
    g = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    transform = {s: z[f"transform_{s}"] for s in SPLITS if f"transform_{s}" in z.files}
    return g, z["layout"], transform, float(z["seconds"])


# ---------------------------------------------------------------- networks


def make_resmlp(d_in, dropout, input_dropout, width=1024, blocks=4):
    import torch.nn as nn

    class ResMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Dropout(input_dropout), nn.Linear(d_in, width))
            self.blocks = nn.ModuleList(
                nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
                              nn.Linear(width, width))
                for _ in range(blocks)
            )
            self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

        def forward(self, x):
            h = self.inp(x)
            for block in self.blocks:
                h = h + block(h)
            return self.out(h)

    return ResMLP()


def budget(graph, epochs, batch):
    """Steps that give as many edge samples as umap-learn's ``epochs`` of this graph."""
    w = graph.tocoo().data
    w = w[w >= w.max() / 200.0]
    return max(1, math.ceil(epochs * float((w / w.max()).sum()) / batch))


def train(X, ref, graph, arch, variant, *, device, steps, batch, lr, neg_rate, seed, eval_every, evaluate, amp):
    """UMAP's loss on ``graph`` as in stage 3b, with an architecture choice and mixed precision."""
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
    build = make_net if arch == "mlp" else make_resmlp
    net = build(X.shape[1], cfg["dropout"], cfg["input_dropout"]).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def snapshot():
        return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    best, best_step, best_state, curve = -np.inf, 0, None, []
    t0, running, since = time.time(), 0.0, 0
    print(f"    {arch}/{variant}: {n_params:,} parameters, {steps:,} steps of {batch:,} edges", flush=True)
    for step in range(1, steps + 1):
        e = torch.searchsorted(cdf, torch.rand(batch, device=device, dtype=torch.float64) * cdf[-1])
        e = e.clamp_max(len(cdf) - 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            zh = net(X[heads[e]].float())
            zt = net(X[tails[e]].float())
        zh, zt = zh.float(), zt.float()
        neg = zt[torch.randint(0, batch, (batch * neg_rate,), device=device)]
        t_pos = a * ((zh - zt).pow(2).sum(1) + 1e-6).pow(b)
        t_neg = a * ((zh.repeat(neg_rate, 1) - neg).pow(2).sum(1) + 1e-6).pow(b)
        loss = torch.log1p(t_pos).mean() + neg_rate * (torch.log1p(t_neg) - torch.log(t_neg)).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        running += float(loss.detach())
        since += 1
        if step % eval_every == 0 or step == steps:
            score = evaluate(net)
            curve.append([step, score])
            if score > best:
                best, best_step, best_state = score, step, snapshot()
            print(
                f"      step {step:7d}/{steps}  loss {running / since:.4f}  validation {score:.4f}"
                f"{'  *' if best_step == step else ''}  {time.time() - t0:6.0f}s",
                flush=True,
            )
            running, since = 0.0, 0
    return net, snapshot(), best_state, best_step, curve, n_params, time.time() - t0


# ---------------------------------------------------------------- snapping


def snap(pos, ref, p, query, snap_nb, snap_sim, words, ecfp_count, m_values, sample=2000):
    """Snap each placed point onto the most similar reference molecule within radius r_M.

    ``p`` are the placed points of ``query`` molecules; ``snap_nb`` and ``snap_sim`` their K_SNAP
    most similar reference molecules (subsample indices, descending Tanimoto). Returns, per M, the
    snapped positions and the numbers the report needs.
    """
    ref_pos = pos[ref]
    tree = cKDTree(ref_pos)
    rng = np.random.default_rng(0)
    probe = p[rng.choice(len(p), min(sample, len(p)), replace=False)]
    best_sim = snap_sim[:, 0].astype(np.float64)
    d_top = np.linalg.norm(pos[snap_nb] - p[:, None, :], axis=2)  # (n, K_SNAP)
    out = {}
    for m in m_values:
        m_eff = min(m, len(ref))
        r = float(np.median(tree.query(probe, k=[m_eff], workers=-1)[0][:, 0]))
        counts = tree.query_ball_point(probe, r, return_length=True, workers=-1)
        inside = d_top <= r
        hit = inside.any(axis=1)
        first = inside.argmax(axis=1)
        chosen = np.where(hit, snap_nb[np.arange(len(p)), first], -1)
        sim = np.where(hit, snap_sim[np.arange(len(p)), first], 0.0).astype(np.float64)
        misses = np.flatnonzero(~hit)
        for a in range(0, len(misses), 256):
            rows = misses[a : a + 256]
            for row, cand in zip(rows, tree.query_ball_point(p[rows], r, workers=-1)):
                if not cand:
                    continue
                c = ref[np.asarray(cand)]
                inter = np.bitwise_count(words[c] & words[query[row]]).sum(axis=1)
                s = inter / np.maximum(ecfp_count[c] + ecfp_count[query[row]] - inter, 1)
                j = int(np.argmax(s))
                chosen[row], sim[row] = c[j], s[j]
        xy = np.where(chosen[:, None] >= 0, pos[np.maximum(chosen, 0)], p)
        out[m] = {
            "xy": xy.astype(np.float32),
            "radius": r,
            "median_count": float(np.median(counts)),
            "mean_count": float(np.mean(counts)),
            "found_in_top": float(hit.mean()),
            "empty": float((chosen < 0).mean()),
            "exact": float((sim >= best_sim - 1e-9).mean()),
            "similarity_kept": float(np.mean(sim / np.maximum(best_sim, 1e-9))),
        }
    return out


# ---------------------------------------------------------------- stage train


def stage_train(args):
    import torch
    import umap

    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and not args.no_amp
    s = setup(args)
    graph_name, input_name = CONFIGS[args.config]
    ref, fitted, held, ecfp, mf, n = s["ref"], s["fitted"], s["held"], s["ecfp"], s["mf"], s["n"]
    graph, layout, transform, graph_seconds = load_graph(args, ref)
    print(
        f"== {args.dataset} `{args.config}` {args.arch}: {len(ref):,} reference of {n:,}; held out "
        f"{len(held['random']):,} random, {len(held['scaffold']):,} in {s['n_series']:,} scaffold series; "
        f"{graph.nnz:,} edges; {device}{' with mixed precision' if amp else ''}",
        flush=True,
    )

    t0 = time.time()
    words = np.ascontiguousarray(np.packbits(ecfp, axis=1)).view(np.uint64)
    ecfp_count = ecfp.sum(axis=1)
    ref_tensors = (torch.as_tensor(ecfp[ref].view(np.uint8), device=device), torch.as_tensor(mf[ref], device=device))
    common = (ecfp, ecfp_count, mf, words, s["props"], s["scaffold"], ref_tensors, device)
    scorers = {
        "fitted": Scorer(ref, fitted, *common),
        "val": Scorer(ref, held["val"], *common),
        "random": Scorer(ref, held["random"], *common),
        "scaffold": Scorer(ref, held["scaffold"], *common, scaffold_metric=False),
    }
    top = {}
    for split in SPLITS:
        q = held[split]
        i, sim = knn_torch(ecfp[q].view(np.uint8), ref_tensors[0], "tanimoto", min(K_SNAP, len(ref)),
                           np.full(len(q), -1), device)
        top[split] = (ref[i], sim)
    del ref_tensors, common
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"  exact neighbours in {time.time() - t0:.0f}s", flush=True)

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

    results, snaps = {}, {}

    def score_map(key, pos, own=None, network=False):
        vals, _, _ = scorers["fitted"].score(pos)
        add(results, (key, "fitted"), vals)
        line = [f"fitted {vals['prop_r2@15']:.3f}/{vals['scaffold']:.3f}"]
        for split in SPLITS:
            sc = scorers[split]
            places = {}
            if own is not None:
                places["network" if network else "transform"] = own[split]
            places["nearest[molformer]"] = pos[sc.mf_nb[:, 0]]
            places["nearest[ecfp]"] = pos[sc.ecfp_nb[:, 0]]
            if network:
                t1 = time.time()
                snapped = snap(pos, ref, own[split], sc.q, *top[split], words, ecfp_count, args.snap_m)
                for m, info in snapped.items():
                    places[f"snap@{m}"] = info.pop("xy")
                    add(snaps, (key, split, str(m)), info)
                line.append(f"[snap {time.time() - t1:.0f}s]")
            for placement, xy in places.items():
                p = pos.copy()
                p[sc.q] = xy
                vals, _, _ = sc.score(p)
                add(results, (key, "placed", placement, split), vals)
                line.append(f"{split}/{placement} {vals['prop_r2@15']:.3f}")
        print(f"    {key:24s} " + "  ".join(line), flush=True)

    pos_umap = np.full((n, 2), np.nan, np.float32)
    pos_umap[ref] = layout
    score_map("umap", pos_umap, transform or None)

    if input_name == "molformer":
        mu, sd = mf[ref].mean(axis=0), np.maximum(mf[ref].std(axis=0), 1e-6)
        X = torch.as_tensor((mf - mu) / sd, dtype=torch.float32, device=device)
    else:
        mu = sd = None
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

    steps = args.steps or budget(graph, args.epochs, args.batch)
    eval_every = args.eval_every or max(steps // 20, 1)
    validation, curves, runs = {}, {}, {}
    for variant in args.variants:
        for r in range(args.repeats):
            print(f"  training {args.arch}/{variant} r{r}", flush=True)
            net, final_state, best_state, best_step, curve, n_params, seconds = train(
                X, ref, graph, args.arch, variant, device=device, steps=steps, batch=args.batch, lr=args.lr,
                neg_rate=args.neg_rate, seed=r, eval_every=eval_every, evaluate=evaluate, amp=amp,
            )
            validation.setdefault(variant, []).append(
                {"best": max(c[1] for c in curve), "best_step": best_step, "final": curve[-1][1]}
            )
            curves.setdefault(variant, []).append(curve)
            runs.setdefault(variant, []).append({"parameters": n_params, "seconds": seconds})
            for ckpt, state in (("final", final_state), ("early", best_state)):
                if ckpt == "final" and best_step == steps:
                    continue  # the same weights as "early": score once
                net.load_state_dict(state)
                pos = np.full((n, 2), np.nan, np.float32)
                pos[all_rows] = forward(net, X, all_rows_t)
                score_map(f"encoder[{variant}/{ckpt}]", pos, {sp: pos[held[sp]] for sp in SPLITS}, network=True)
            torch.save(
                {"state_dict": best_state, "arch": args.arch, "variant": variant, "config": args.config,
                 "size": args.size, "best_step": best_step, "input_scale": (mu, sd)},
                data.cache_dir() / f"{args.dataset}_snap_{args.config}_{args.size}_{args.arch}_{variant}_r{r}.pt",
            )
            del net

    selected = max(validation, key=lambda v: np.mean([x["best"] for x in validation[v]]))
    meta = {
        "dataset": args.dataset, "config": args.config, "graph": graph_name, "input": input_name, "arch": args.arch,
        "size": args.size, "n": n, "total": s["total"], "n_random": len(held["random"]),
        "n_scaffold": len(held["scaffold"]), "n_series": s["n_series"], "n_val": len(held["val"]),
        "n_fitted": len(fitted), "variants": args.variants, "repeats": args.repeats, "epochs": args.epochs,
        "steps": steps, "eval_every": eval_every, "batch": args.batch, "lr": args.lr, "neg_rate": args.neg_rate,
        "amp": amp, "seed": args.seed, "edges": int(graph.nnz), "snap_m": args.snap_m, "k_snap": K_SNAP,
        "graph_minutes": graph_seconds / 60, "device": device if device == "cpu" else torch.cuda.get_device_name(0),
        "umap": umap.__version__, "torch": torch.__version__, "minutes": (time.time() - t_start) / 60,
        "m_decide": M_DECIDE, "gap_random": GAP_RANDOM, "gap_scaffold": GAP_SCAFFOLD,
    }
    res = {"meta": meta, "references": references, "results": results, "snaps": snaps, "validation": validation,
           "curves": curves, "runs": runs, "selected": selected}
    folder = data.data_root() / "benchmark" / args.dataset / "pilot_snap"
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{args.config}_{args.size}_{args.arch}"
    stem.with_suffix(".json").write_text(json.dumps(res, indent=2))
    md = task_md(res)
    stem.with_suffix(".md").write_text(md)
    print("\n" + md, flush=True)
    print(f"report: {stem.with_suffix('.md')}", flush=True)
    return 0


# ---------------------------------------------------------------- reports


def task_summary(res):
    maps, meta = res["results"], res["meta"]
    sel = f"encoder[{res['selected']}/early]"
    m_dec = min(meta["snap_m"], key=lambda m: abs(m - meta["m_decide"]))
    out = {"selected": res["selected"], "m_decide": m_dec,
           "fitted_umap": mean(maps["umap"]["fitted"]["prop_r2@15"]),
           "fitted_encoder": mean(maps[sel]["fitted"]["prop_r2@15"]),
           "parameters": res["runs"][res["selected"]][0]["parameters"]}
    for split in SPLITS:
        def p(key, placement):
            return mean(maps.get(key, {}).get("placed", {}).get(placement, {}).get(split, {}).get("prop_r2@15", []))

        server = {f"umap {x}": p("umap", x) for x in SERVER}
        server.update({f"encoder {x}": p(sel, x) for x in SERVER[1:]})
        best_name = max((k for k in server if np.isfinite(server[k])), key=lambda k: server[k])
        info = res["snaps"][sel][split][str(m_dec)]
        out[split] = {
            "network": p(sel, "network"),
            "snap": p(sel, f"snap@{m_dec}"),
            "server": server[best_name],
            "server_name": best_name,
            "download_mb": mean(info["median_count"]) * FP_BYTES / 1e6,
            "exact": mean(info["exact"]),
        }
        out[split]["gap"] = out[split]["server"] - out[split]["snap"]
    return out


def task_md(res):
    meta, maps = res["meta"], res["results"]
    head = "| map | placement | " + " | ".join(SHOW) + " |\n|---|---|" + "---|" * len(SHOW)
    lines = [
        f"# Snap pilot: `{meta['config']}` set-up, `{meta['arch']}`, {meta['size']:,} reference molecules "
        f"({meta['dataset']})",
        "",
        f"Graph `{meta['graph']}`, input `{meta['input']}`, {meta['edges']:,} edges (umap-learn took "
        f"{meta['graph_minutes']:.0f} min). {meta['steps']:,} steps of {meta['batch']:,} edges ({meta['epochs']} "
        f"umap-learn epochs' worth), {meta['repeats']} repeat(s), on {meta['device']}"
        f"{' with mixed precision' if meta['amp'] else ''}; {meta['minutes']:.0f} min.",
        "",
        "## Validation",
        "",
        "| variant | parameters | minutes | best validation (step) | at the last step |",
        "|---|---|---|---|---|",
    ]
    for v, runs in res["validation"].items():
        info = res["runs"][v]
        lines.append(
            f"| {v} | {info[0]['parameters']:,} | " + ", ".join(f"{x['seconds'] / 60:.0f}" for x in info) + " | "
            + ", ".join(f"{x['best']:.4f} ({x['best_step']:,})" for x in runs) + " | "
            + ", ".join(f"{x['final']:.4f}" for x in runs) + " |"
        )
    lines += ["", f"Selected by mean best validation: **{res['selected']}**.", "", "## Map quality (reference molecules)", "",
              "| map | " + " | ".join(SHOW) + " |", "|---|" + "---|" * len(SHOW)]
    for name, v in res["references"]["fitted"].items():
        lines.append(f"| {name} | " + " | ".join(f"{v[m]:.3f}" for m in SHOW) + " |")
    for key, m in maps.items():
        lines.append(f"| {key} | " + " | ".join(fmt(m["fitted"].get(x)) for x in SHOW) + " |")
    for split, title in (("random", "random held-out molecules"), ("scaffold", "scaffold series missing from the map")):
        lines += ["", f"## Placement: {title}", "", head]
        for name, v in res["references"][split].items():
            lines.append(f"| {name} | — | " + " | ".join("—" if not np.isfinite(v[m]) else f"{v[m]:.3f}" for m in SHOW) + " |")
        for key, m in maps.items():
            for placement, splits in m.get("placed", {}).items():
                if split in splits:
                    lines.append(f"| {key} | {placement} | " + " | ".join(fmt(splits[split].get(x)) for x in SHOW) + " |")
        lines += ["", "| map | M | radius | molecules in ball (median, mean) | download (median) | "
                  "found among top 1,000 | exact most similar | similarity kept |", "|---|---|---|---|---|---|---|---|"]
        for key, by_split in res["snaps"].items():
            for m, info in by_split.get(split, {}).items():
                lines.append(
                    f"| {key} | {int(m):,} | {mean(info['radius']):.3g} | {mean(info['median_count']):,.0f}, "
                    f"{mean(info['mean_count']):,.0f} | {mean(info['median_count']) * FP_BYTES / 1e6:.2f} MB | "
                    f"{mean(info['found_in_top']):.3f} | {mean(info['exact']):.3f} | {mean(info['similarity_kept']):.3f} |"
                )
    s = task_summary(res)
    lines += ["", "## Gap", ""]
    for split in SPLITS:
        x = s[split]
        lines.append(
            f"- {split}: snap@{s['m_decide']:,} {x['snap']:.3f} (network alone {x['network']:.3f}), best server "
            f"placement {x['server']:.3f} ({x['server_name']}), gap {x['gap']:+.3f}; download {x['download_mb']:.2f} MB, "
            f"exact most similar {x['exact']:.3f}"
        )
    return "\n".join(lines) + "\n"


def summarise(slug):
    folder = data.data_root() / "benchmark" / slug / "pilot_snap"
    tasks = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    if not tasks:
        raise SystemExit(f"no task results in {folder}")
    lines = [
        f"# Snap pilot summary ({slug})",
        "",
        "Property R²@15 of placed molecules, random / scaffold split. `snap`: the network (variant picked "
        "by validation, best validation step) places, then the molecule snaps onto its most similar "
        "reference molecule (ECFP4 Tanimoto) within the radius whose median ball holds M molecules. "
        "`server`: the best of `UMAP.transform` and nearest-molecule placement on the umap-learn or the "
        "encoder map. Gap = server − snap.",
        "",
        "| set-up | size | arch | variant | parameters | map: umap / encoder | network alone | snap | server | gap | download |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    decided = []
    sizes = sorted({t["meta"]["size"] for t in tasks})
    for t in sorted(tasks, key=lambda t: (t["meta"]["config"], t["meta"]["size"], t["meta"]["arch"])):
        m, s = t["meta"], task_summary(t)
        r, c = s["random"], s["scaffold"]
        lines.append(
            f"| {m['config']} | {m['size']:,} | {m['arch']} | {s['selected']} | {s['parameters']:,} | "
            f"{s['fitted_umap']:.3f} / {s['fitted_encoder']:.3f} | {r['network']:.3f} / {c['network']:.3f} | "
            f"{r['snap']:.3f} / {c['snap']:.3f} (M {s['m_decide']:,}) | {r['server']:.3f} / {c['server']:.3f} | "
            f"{r['gap']:+.3f} / {c['gap']:+.3f} | {r['download_mb']:.1f} MB |"
        )
        if m["size"] == sizes[-1]:
            ok = r["gap"] <= GAP_RANDOM and c["gap"] <= GAP_SCAFFOLD
            decided.append(f"- `{m['config']}` / {m['arch']}: random gap {r['gap']:+.3f} (≤ {GAP_RANDOM}), scaffold "
                           f"gap {c['gap']:+.3f} (≤ {GAP_SCAFFOLD}): {'PASS' if ok else 'FAIL'}")
            decided[-1] = (ok, decided[-1])
    lines += [
        "",
        "## Decision",
        "",
        f"Pre-registered: at the largest size ({sizes[-1]:,}), for at least one set-up and architecture, snapping "
        f"with a median download of {M_DECIDE:,} molecules within {GAP_RANDOM} of the best server placement on "
        f"the random split and {GAP_SCAFFOLD} on the scaffold split.",
        "",
        *(text for _, text in decided),
        "",
        f"**{'GO' if any(ok for ok, _ in decided) else 'NO-GO'}.**",
        "",
    ]
    md = "\n".join(lines)
    out = data.data_root() / "benchmark" / slug
    (out / "pilot_snap.md").write_text(md)
    print(md)
    print(f"report: {out / 'pilot_snap.md'}")
    return 0


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--summarise", action="store_true", help="merge the finished training tasks into one report")
    ap.add_argument("--stage", choices=("graph", "train"))
    ap.add_argument("--config", choices=CONFIGS)
    ap.add_argument("--size", type=int)
    ap.add_argument("--arch", choices=ARCHS, default="mlp")
    ap.add_argument("--variants", nargs="+", default=["plain", "reg+aug"], choices=VARIANTS)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=200, help="training length in umap-learn epochs (default 200)")
    ap.add_argument("--steps", type=int, default=0, help="training steps; overrides --epochs")
    ap.add_argument("--eval-every", type=int, default=0, help="validation interval (default: 20 per run)")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--neg-rate", type=int, default=5)
    ap.add_argument("--no-amp", action="store_true", help="train in full precision on the GPU")
    ap.add_argument("--snap-m", type=int, nargs="+", default=[100, 1_000, 10_000, 100_000])
    ap.add_argument("--n", type=int, default=1_100_000)
    ap.add_argument("--fitted", type=int, default=20_000)
    ap.add_argument("--random", type=int, default=20_000)
    ap.add_argument("--scaffold", type=int, default=20_000)
    ap.add_argument("--val", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpus", type=int, default=data._workers())
    args = ap.parse_args(argv)
    if args.summarise:
        return summarise(args.dataset)
    if args.stage is None or args.config is None or args.size is None:
        ap.error("--stage, --config and --size are needed unless --summarise")
    return stage_graph(args) if args.stage == "graph" else stage_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
