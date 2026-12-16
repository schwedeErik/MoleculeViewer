"""Run the ranking benchmark.

From ``backend/``::

    python -m benchmark --dataset zinc250k
    python -m benchmark --dataset zinc250k --quick 20000      # smoke test on a subset
    python -m benchmark --dataset zinc250k --rankings live fixed shuffled

Writes ``data/benchmark/<dataset>/`` (report.md, CSVs, figures).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from . import data, report
from .data import PROPERTY_NAMES
from .metrics import GlobalScorer, prefix_ladder
from .rankings import RANKINGS
from .viewports import GRID, sample_viewports, score_views


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="zinc250k")
    ap.add_argument("--rankings", nargs="+", default=list(RANKINGS), choices=list(RANKINGS))
    ap.add_argument("--quick", type=int, default=0, help="use a random subset of this many molecules")
    ap.add_argument("--refresh", action="store_true", help="recompute cached features")
    args = ap.parse_args()
    if report.BASELINE not in args.rankings:
        args.rankings.append(report.BASELINE)

    t0 = time.time()
    print(f"loading {args.dataset}…", flush=True)
    bundle = data.load(args.dataset, refresh=args.refresh)
    if args.quick:
        bundle = data.subset(bundle, args.quick)
    print(f"  {bundle.n:,} molecules, {bundle.n_scaffolds:,} scaffolds ({time.time() - t0:.0f}s)", flush=True)

    ks = prefix_ladder(bundle.n)
    scorer = GlobalScorer(bundle)
    views = sample_viewports(bundle)
    print(f"  k ladder {ks}; {len(views)} viewports", flush=True)

    g_rows, v_rows = [], []
    for name in args.rankings:
        r = RANKINGS[name]
        for seed in r.seeds:
            t = time.time()
            order = np.asarray(r.fn(bundle, seed), dtype=np.int64)
            if len(order) != bundle.n or not np.array_equal(np.sort(order), np.arange(bundle.n)):
                raise ValueError(f"ranking {name} did not return a permutation")
            t_rank = time.time() - t
            for row in scorer.score(order, ks):
                g_rows.append({"ranking": name, "seed": seed, **row})
            for row in score_views(bundle, order, views):
                v_rows.append({"ranking": name, "seed": seed, **row})
            print(f"  {name} seed {seed}: ranked in {t_rank:.1f}s, scored in {time.time() - t - t_rank:.1f}s", flush=True)

    out = data.repo_root() / "data" / "benchmark" / bundle.slug
    meta = {
        "dataset": bundle.slug,
        "n": bundle.n,
        "n_scaffolds": bundle.n_scaffolds,
        "rankings": args.rankings,
        "shuffle_seeds": len(RANKINGS[report.BASELINE].seeds),
        "properties": list(PROPERTY_NAMES),
        "grid": GRID,
        "n_views": len(views),
        "k_ladder": ks,
        "seconds": round(time.time() - t0, 1),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    summary = report.write(pd.DataFrame(g_rows), pd.DataFrame(v_rows), out, meta)
    print(summary[summary.ranking != report.BASELINE].pivot(index="ranking", columns="metric", values="gap_closed").round(2).to_string())
    print(f"\nreport: {out / 'report.md'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
