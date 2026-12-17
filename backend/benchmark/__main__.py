"""Run the ranking benchmark.

From ``backend/``::

    python -m benchmark --dataset zinc250k                       # everything, one process
    python -m benchmark --dataset zinc250k --quick 20000         # smoke test on a subset
    python -m benchmark --dataset zinc250k --rankings tanimoto_coverage   # re-score one ranking

Stages, for running in parallel on a cluster (see ``benchmark/slurm/README.md``)::

    python -m benchmark --dataset chembl13m --stage prepare      # locally: export from Postgres

A dataset can instead be built on the cluster from a Hugging Face SMILES set (see build.py)::

    python -m benchmark --dataset zinc250k_mf --stage download --repo-id edmanft/zinc250k
    python -m benchmark --dataset zinc250k_mf --stage umap       # after embed and rank
    python -m benchmark --dataset zinc250k_mf --stage export --name "ZINC 250k (MoLFormer)"

    python -m benchmark --dataset chembl13m --stage features     # fingerprints, scaffolds, properties
    python -m benchmark --dataset chembl13m --stage embed        # MoLFormer embeddings (GPU)
    python -m benchmark --dataset chembl13m --stage rank         # embedding orders, e.g. herding (GPU)
    python -m benchmark --dataset chembl13m --list-tasks         # one line per (ranking, seed)
    python -m benchmark --dataset chembl13m --stage score --task 3
    python -m benchmark --dataset chembl13m --stage ae           # autoencoder measure (GPU), all tasks
    python -m benchmark --dataset chembl13m --stage report

Each scored (ranking, seed) is written to ``data/benchmark/<dataset>/parts/``;
the report merges every part present, so re-scoring one ranking keeps the rest.
"""

from __future__ import annotations

import argparse
import os
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, report
from .data import PROPERTY_NAMES
from .metrics import AE_METRIC_NAMES, GlobalScorer, prefix_ladder
from .rankings import RANKINGS
from .viewports import GRID, sample_viewports, score_views


def tasks(rankings: list[str]) -> list[tuple[str, int]]:
    return [(name, seed) for name in rankings for seed in RANKINGS[name].seeds]


def out_dir(slug: str) -> Path:
    return data.data_root() / "benchmark" / slug


def score(bundle: data.Bundle, todo: list[tuple[str, int]]) -> None:
    ks = prefix_ladder(bundle.n)
    scorer = GlobalScorer(bundle)
    views = sample_viewports(bundle)
    parts = out_dir(bundle.slug) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    print(f"  k ladder {ks}; {len(views)} viewports", flush=True)
    for name, seed in todo:
        t = time.time()
        order = np.asarray(RANKINGS[name].fn(bundle, seed), dtype=np.int64)
        if len(order) != bundle.n or not np.array_equal(np.sort(order), np.arange(bundle.n)):
            raise ValueError(f"ranking {name} did not return a permutation")
        t_rank = time.time() - t
        g = pd.DataFrame([{"ranking": name, "seed": seed, **row} for row in scorer.score(order, ks)])
        v = pd.DataFrame([{"ranking": name, "seed": seed, **row} for row in score_views(bundle, order, views)])
        g.to_csv(parts / f"{name}_s{seed}_global.csv", index=False)
        v.to_csv(parts / f"{name}_s{seed}_viewports.csv", index=False)
        meta = {"n": bundle.n, "n_scaffolds": bundle.n_scaffolds, "n_views": len(views), "k_ladder": ks}
        (parts / "_meta.json").write_text(json.dumps(meta))
        print(f"  {name} seed {seed}: ranked in {t_rank:.1f}s, scored in {time.time() - t - t_rank:.1f}s", flush=True)


def rank_gpu(slug: str, names: list[str]) -> None:
    """Compute and cache the orders of GPU rankings, so the CPU scoring array only loads them."""
    gpu = [n for n in names if RANKINGS[n].gpu]
    if not gpu:
        print("  no GPU rankings selected", flush=True)
        return
    inputs = data.load_inputs(slug)
    for name in gpu:
        for seed in RANKINGS[name].seeds:
            t = time.time()
            order = np.asarray(RANKINGS[name].fn(inputs, seed), dtype=np.int64)
            if len(order) != inputs.n or not np.array_equal(np.sort(order), np.arange(inputs.n)):
                raise ValueError(f"ranking {name} did not return a permutation")
            print(f"  {name} seed {seed}: {time.time() - t:.0f}s", flush=True)


def score_ae(bundle: data.Bundle, todo: list[tuple[str, int]]) -> None:
    """Train-on-top-k autoencoder for each (ranking, seed); written next to the other parts."""
    from .autoencoder import AutoencoderScorer

    scorer = AutoencoderScorer(bundle)
    parts = out_dir(bundle.slug) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    print(f"  autoencoder on {scorer.device}, k = {scorer.ks()}, {len(scorer.eval_idx):,} molecules reconstructed", flush=True)
    for name, seed in todo:
        path = parts / f"{name}_s{seed}_ae.csv"
        if path.is_file():
            print(f"  {name} seed {seed}: already scored", flush=True)
            continue
        t = time.time()
        order = np.asarray(RANKINGS[name].fn(bundle, seed), dtype=np.int64)
        rows = scorer.score(order)
        pd.DataFrame([{"ranking": name, "seed": seed, **r} for r in rows]).to_csv(path, index=False)
        print(f"  {name} seed {seed}: " + ", ".join(f"k={r['k']} err {r['ae_mean_err']:.3f}" for r in rows)
              + f" ({time.time() - t:.0f}s)", flush=True)


def write_report(slug: str) -> None:
    out = out_dir(slug)
    parts = out / "parts"
    g_files = sorted(parts.glob("*_global.csv"))
    if not g_files:
        raise SystemExit(f"no scored parts in {parts}")
    raw_g = pd.concat([pd.read_csv(f) for f in g_files], ignore_index=True)
    ae_files = sorted(parts.glob("*_ae.csv"))
    if ae_files:
        ae = pd.concat([pd.read_csv(f) for f in ae_files], ignore_index=True)[["ranking", "seed", "k", *AE_METRIC_NAMES]]
        raw_g = raw_g.merge(ae, on=["ranking", "seed", "k"], how="left")
    for col in AE_METRIC_NAMES:
        if col not in raw_g:
            raw_g[col] = np.nan
    raw_v = pd.concat([pd.read_csv(f) for f in sorted(parts.glob("*_viewports.csv"))], ignore_index=True)
    present = set(raw_g.ranking)
    if report.BASELINE not in present:
        raise SystemExit(f"the {report.BASELINE} baseline has not been scored yet")
    part_meta = json.loads((parts / "_meta.json").read_text())
    meta = {
        "dataset": slug,
        **part_meta,
        "rankings": [r for r in RANKINGS if r in present],
        "shuffle_seeds": int(raw_g[raw_g.ranking == report.BASELINE].seed.nunique()),
        "properties": list(PROPERTY_NAMES),
        "grid": GRID,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    summary = report.write(raw_g, raw_v, out, meta)
    table = summary[summary.ranking != report.BASELINE].pivot(index="ranking", columns="metric", values="gap_closed")
    print(table.round(2).to_string())
    print(f"\nreport: {out / 'report.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="zinc250k")
    ap.add_argument("--rankings", nargs="+", default=list(RANKINGS), choices=list(RANKINGS))
    ap.add_argument("--stage", choices=["prepare", "download", "all", "features", "embed", "rank", "umap", "export", "score", "ae", "report"], default="all")
    ap.add_argument("--task", type=int, help="score only this task index (see --list-tasks)")
    ap.add_argument("--list-tasks", action="store_true")
    ap.add_argument("--list-gpu", action="store_true", help="print the selected rankings that need --stage rank")
    ap.add_argument("--quick", type=int, default=0, help="use a random subset of this many molecules")
    ap.add_argument("--refresh", action="store_true", help="recompute cached features")
    ap.add_argument("--repo-id", help="download: Hugging Face dataset id")
    ap.add_argument("--column", default="smiles", help="download: SMILES column")
    ap.add_argument("--splits", nargs="+", default=["train"], help="download: dataset splits to concatenate")
    ap.add_argument("--limit", type=int, default=0, help="download: keep at most this many rows (0 = all)")
    ap.add_argument("--name", help="export: display name in the app")
    ap.add_argument("--no-csv-embedding", action="store_true", help="export: leave the embedding out of the CSV")
    args = ap.parse_args()

    todo = tasks(args.rankings)
    if args.list_tasks:
        for i, (name, seed) in enumerate(todo):
            print(i, name, seed)
        return
    if args.list_gpu:
        for name in args.rankings:
            if RANKINGS[name].gpu:
                print(name)
        return
    if args.task is not None:
        todo = [todo[args.task]]

    t0 = time.time()
    if args.stage == "prepare":
        print(f"exported {data.prepare_input(args.dataset)}")
        return
    if args.stage in ("download", "umap", "export"):
        from . import build

        if args.stage == "download":
            if not args.repo_id:
                raise SystemExit("--stage download needs --repo-id")
            build.download(args.dataset, args.repo_id, args.column, args.splits, args.limit)
        elif args.stage == "umap":
            build.project(args.dataset)
        else:
            build.export(args.dataset, name=args.name, csv_embedding=not args.no_csv_embedding)
        print(f"done in {time.time() - t0:.0f}s")
        return
    slug = args.dataset if not args.quick else f"{args.dataset}_sub{args.quick}"
    if args.stage == "embed":
        from . import embeddings

        inp = np.load(data.input_path(args.dataset), allow_pickle=True)
        existed = os.path.isfile(embeddings.embedding_path(args.dataset)) and not args.refresh
        embeddings.load(args.dataset, inp["smiles"], refresh=args.refresh)
        if existed:  # rerunning the stage on a cached file checks it and repairs NaN/inf rows
            embeddings.repair(args.dataset, inp["smiles"])
        return
    if args.stage == "rank":
        if args.quick:
            raise SystemExit("--stage rank works on whole datasets; --quick runs rank inside the score stage")
        rank_gpu(args.dataset, args.rankings)
        print(f"done in {time.time() - t0:.0f}s")
        return
    if args.stage in ("all", "features", "score", "ae"):
        print(f"loading {args.dataset}…", flush=True)
        bundle = data.load(args.dataset, refresh=args.refresh, coordinates=args.stage != "features")
        if args.quick:
            bundle = data.subset(bundle, args.quick)
        print(f"  {bundle.n:,} molecules, {bundle.n_scaffolds:,} scaffolds ({time.time() - t0:.0f}s)", flush=True)
        if args.stage in ("all", "score"):
            score(bundle, todo)
        if args.stage == "ae":
            score_ae(bundle, todo)
    if args.stage in ("all", "report"):
        write_report(slug)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
