"""Normalise raw scores against random order and write tables, figures and a summary."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import GLOBAL_METRICS, Metric
from .rankings import RANKINGS
from .viewports import BUDGETS, VIEW_METRICS

BASELINE = "shuffled"
COLOURS = {
    "live": "#D85A30",
    "fixed": "#1D9E75",
    "stratified": "#534AB7",
    "tanimoto_diversity": "#D4537E",
    "tanimoto_coverage": "#185FA5",
    "tanimoto_herding": "#BA7517",
    "embed_herding": "#0F766E",
    "embed_typicality": "#9A3412",
}


def _gap(df: pd.DataFrame, metrics: tuple[Metric, ...], keys: list[str]) -> pd.DataFrame:
    """Per (ranking, keys): mean over seeds, gap closed vs the shuffled baseline, and z-score."""
    long = df.melt(id_vars=["ranking", "seed", *keys], value_vars=[m.name for m in metrics], var_name="metric")
    per_seed = long.groupby(["ranking", "seed", *keys, "metric"], as_index=False)["value"].mean()
    base = (
        per_seed[per_seed.ranking == BASELINE]
        .groupby([*keys, "metric"])["value"]
        .agg(rand_mean="mean", rand_std="std")
        .reset_index()
    )
    agg = per_seed.groupby(["ranking", *keys, "metric"], as_index=False)["value"].agg(["mean", "std"])
    agg = agg.rename(columns={"mean": "value", "std": "seed_std"}).merge(base, on=[*keys, "metric"])
    meta = {m.name: m for m in metrics}
    ideal = agg.metric.map(lambda n: meta[n].ideal)
    sign = agg.metric.map(lambda n: 1.0 if meta[n].higher_is_better else -1.0)
    denom = ideal - agg.rand_mean
    agg["gap_closed"] = np.where(np.abs(denom) > 1e-9, (agg.value - agg.rand_mean) / denom, np.nan)
    agg["z"] = np.where(agg.rand_std > 0, sign * (agg.value - agg.rand_mean) / agg.rand_std, np.nan)
    return agg


def _label(name: str) -> str:
    return RANKINGS[name].label if name in RANKINGS else name


def _plot_global(raw: pd.DataFrame, out: Path) -> None:
    metrics = [m for m in GLOBAL_METRICS if raw[m.name].notna().any()]
    rows = -(-len(metrics) // 3)
    fig, axes = plt.subplots(rows, 3, figsize=(15, 4 * rows), squeeze=False)
    for ax in axes.flat[len(metrics):]:
        ax.set_visible(False)
    for ax, m in zip(axes.flat, metrics):
        per = raw.dropna(subset=[m.name]).groupby(["ranking", "k"])[m.name].agg(["mean", "std"]).reset_index()
        base = per[per.ranking == BASELINE]
        ax.fill_between(base.k, base["mean"] - 2 * base["std"], base["mean"] + 2 * base["std"],
                        color="#888780", alpha=0.25, label="Shuffled ±2σ")
        ax.plot(base.k, base["mean"], color="#888780", lw=1)
        for name, grp in per[per.ranking != BASELINE].groupby("ranking"):
            ax.plot(grp.k, grp["mean"], marker="o", ms=3, lw=1.5, color=COLOURS.get(name), label=_label(name))
        ax.set_xscale("log")
        ax.set_title(m.label + (" ↑" if m.higher_is_better else " ↓"), fontsize=10)
        ax.set_xlabel("k (molecules shown)")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_views(gap: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(len(BUDGETS), len(VIEW_METRICS), figsize=(14, 3.2 * len(BUDGETS)), squeeze=False)
    for r, budget in enumerate(BUDGETS):
        for c, m in enumerate(VIEW_METRICS):
            ax = axes[r][c]
            sub = gap[(gap.metric == m.name) & (gap.budget == budget)]
            if sub.empty:
                ax.set_visible(False)
                continue
            base = sub[sub.ranking == BASELINE].sort_values("level")
            band = 2 * base.rand_std / np.abs(m.ideal - base.rand_mean)
            ax.fill_between(base.level, -band, band, color="#888780", alpha=0.25, label="Shuffled ±2σ")
            ax.axhline(0, color="#888780", lw=1)
            for name, grp in sub[sub.ranking != BASELINE].groupby("ranking"):
                grp = grp.sort_values("level")
                ax.plot(grp.level, grp.gap_closed, marker="o", ms=3, lw=1.5, color=COLOURS.get(name), label=_label(name))
            ax.set_xscale("log", base=2)
            ax.set_title(f"{m.label}\nbudget {budget:,}", fontsize=9)
            ax.set_xlabel("zoom level")
            ax.set_ylabel("gap closed vs random")
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_summary(summary: pd.DataFrame, out: Path) -> None:
    pivot = summary.pivot(index="ranking", columns="metric", values="gap_closed")
    order = [m.name for m in (*GLOBAL_METRICS, *VIEW_METRICS) if m.name in pivot.columns]
    pivot = pivot[order]
    fig, ax = plt.subplots(figsize=(1.3 * len(order) + 2, 0.6 * len(pivot) + 1.5))
    # Colours clip at ±1 (values below −1 mean "worse than random by more than random's own gap");
    # the printed numbers stay exact.
    im = ax.imshow(np.clip(pivot.values, -1, 1), cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(order)), order, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(pivot)), [_label(r) for r in pivot.index], fontsize=9)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="gap closed vs random (mean)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _md_table(df: pd.DataFrame, index: str, columns: str, values: str, fmt: str) -> str:
    pivot = df.pivot(index=index, columns=columns, values=values)
    head = "| " + index + " | " + " | ".join(str(c) for c in pivot.columns) + " |"
    sep = "|" + "---|" * (len(pivot.columns) + 1)
    lines = [head, sep]
    for idx, row in pivot.iterrows():
        cells = [format(v, fmt) if np.isfinite(v) else "–" for v in row.values]
        lines.append(f"| {_label(idx) if index == 'ranking' else idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write(raw_global: pd.DataFrame, raw_views: pd.DataFrame, out: Path, meta: dict) -> pd.DataFrame:
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    raw_global.to_csv(out / "raw_global.csv", index=False)
    raw_views.to_csv(out / "raw_viewports.csv", index=False)

    g_gap = _gap(raw_global, GLOBAL_METRICS, ["k"]).dropna(subset=["value"])
    v_gap = _gap(raw_views, VIEW_METRICS, ["level", "budget"])
    g_gap.to_csv(out / "gap_global.csv", index=False)
    v_gap.to_csv(out / "gap_viewports.csv", index=False)

    summary = pd.concat(
        [
            g_gap.groupby(["ranking", "metric"], as_index=False)[["gap_closed", "z"]].mean(),
            v_gap.groupby(["ranking", "metric"], as_index=False)[["gap_closed", "z"]].mean(),
        ]
    )
    summary.to_csv(out / "summary.csv", index=False)

    _plot_global(raw_global, figs / "global_metrics.png")
    _plot_views(v_gap, figs / "viewport_gap.png")
    _plot_summary(summary[summary.ranking != BASELINE], figs / "summary_heatmap.png")

    metric_labels = "\n".join(
        f"- `{m.name}` ({'higher' if m.higher_is_better else 'lower'} is better): {m.label}"
        for m in (*GLOBAL_METRICS, *VIEW_METRICS)
    )
    show_k = [k for k in (1000, 10000, 50000) if k in set(g_gap.k)]
    per_k = "\n\n".join(
        f"**k = {k:,}**\n\n" + _md_table(g_gap[(g_gap.k == k) & (g_gap.ranking != BASELINE)], "ranking", "metric", "gap_closed", "+.2f")
        for k in show_k
    )
    mid = BUDGETS[len(BUDGETS) // 2]
    per_level = "\n\n".join(
        f"**{m.name}, budget {mid:,}** (columns = zoom level)\n\n"
        + _md_table(v_gap[(v_gap.metric == m.name) & (v_gap.budget == mid) & (v_gap.ranking != BASELINE)], "ranking", "level", "gap_closed", "+.2f")
        for m in VIEW_METRICS
    )
    text = f"""# Ranking benchmark: {meta['dataset']}

{meta['n']:,} molecules, {meta['n_scaffolds']:,} scaffolds. Rankings: {', '.join(_label(r) for r in meta['rankings'])}.

Scores are **gap closed** against the mean of {meta['shuffle_seeds']} shuffled orders: 0 = no better than random,
1 = ideal value, negative = worse than random. MACCS rankings see only MACCS bits; Tanimoto
rankings see ECFP4, so for them the ECFP4 columns (`cov_*`, `covered_04`, `redundancy`) are their own
space and only the atom-pair columns (`ap_*`) are held out. Coverage and redundancy are measured in
ECFP4 and atom-pair Tanimoto, chemistry in Bemis–Murcko scaffolds, distribution in
RDKit properties ({', '.join(meta['properties'])}), and screen metrics on a {meta['grid']}×{meta['grid']}
grid inside {meta['n_views']} random viewports.

## Summary (mean gap closed over all k / viewports)

{_md_table(summary[summary.ranking != BASELINE], 'ranking', 'metric', 'gap_closed', '+.2f')}

Reading the numbers: for `property_shift` random order is already close to ideal, so gap closed
equals 1 − (shift / random shift): −14 means 15× the shift of a random sample. Values below −1
are coloured as −1 in the heatmap.

Mean z-score against the shuffle spread (|z| > 2 is outside random variation):

{_md_table(summary[summary.ranking != BASELINE], 'ranking', 'metric', 'z', '+.1f')}

![summary](figures/summary_heatmap.png)

## Top-k prefixes

{per_k}

![global](figures/global_metrics.png)

## Viewports

{per_level}

![viewports](figures/viewport_gap.png)

## Metrics

{metric_labels}
"""
    (out / "report.md").write_text(text)
    return summary
