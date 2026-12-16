# Ranking benchmark: zinc250k

249,455 molecules, 129,959 scaffolds. Rankings: Live ranking, Fixed ranking, Stratified random, Shuffled.

Scores are **gap closed** against the mean of 10 shuffled orders: 0 = no better than random,
1 = ideal value, negative = worse than random. Rankings see only MACCS bits; coverage and
redundancy are measured in ECFP4 Tanimoto, chemistry in Bemis–Murcko scaffolds, distribution in
RDKit properties (mw, logp, tpsa, hbd, hba, rot_bonds, rings, fsp3, qed), and screen metrics on a 48×48
grid inside 161 random viewports.

## Summary (mean gap closed over all k / viewports)

| ranking | cov_mean_dist | cov_p95_dist | covered_04 | density_fidelity | property_shift | redundancy | scaffold_share | screen_coverage | view_scaffold_share |
|---|---|---|---|---|---|---|---|---|---|
| Fixed ranking | -0.06 | -0.03 | -0.23 | -1.83 | -14.09 | +0.04 | -0.05 | +0.13 | +0.01 |
| Live ranking | -0.01 | -0.02 | -0.17 | -0.36 | -6.54 | -0.18 | -0.54 | -0.50 | -0.68 |
| Stratified random | +0.00 | -0.00 | -0.00 | +0.04 | +0.15 | +0.01 | +0.06 | +0.02 | +0.01 |

Reading the numbers: for `property_shift` random order is already close to ideal, so gap closed
equals 1 − (shift / random shift): −14 means 15× the shift of a random sample. Values below −1
are coloured as −1 in the heatmap.

Mean z-score against the shuffle spread (|z| > 2 is outside random variation):

| ranking | cov_mean_dist | cov_p95_dist | covered_04 | density_fidelity | property_shift | redundancy | scaffold_share | screen_coverage | view_scaffold_share |
|---|---|---|---|---|---|---|---|---|---|
| Fixed ranking | -25.0 | -13.6 | -18.5 | -71.6 | -69.3 | +5.9 | +7.8 | +10.9 | +8.2 |
| Live ranking | +2.9 | -3.2 | -0.0 | -14.0 | -30.4 | -27.3 | -27.7 | -34.6 | -40.8 |
| Stratified random | +0.2 | +0.2 | -0.0 | +1.0 | +0.8 | +0.7 | +0.2 | +0.9 | +0.0 |

![summary](figures/summary_heatmap.png)

## Top-k prefixes

**k = 1,000**

| ranking | cov_mean_dist | cov_p95_dist | covered_04 | property_shift | redundancy | scaffold_share |
|---|---|---|---|---|---|---|
| Fixed ranking | -0.07 | -0.03 | -0.11 | -8.02 | +0.04 | -0.21 |
| Live ranking | +0.02 | +0.01 | +0.08 | -2.20 | -0.17 | -0.47 |
| Stratified random | +0.00 | +0.00 | -0.00 | +0.21 | +0.01 | +0.05 |

**k = 10,000**

| ranking | cov_mean_dist | cov_p95_dist | covered_04 | property_shift | redundancy | scaffold_share |
|---|---|---|---|---|---|---|
| Fixed ranking | -0.07 | -0.03 | -0.52 | -15.32 | +0.03 | +0.01 |
| Live ranking | -0.01 | -0.02 | -0.06 | -6.76 | -0.25 | -0.71 |
| Stratified random | +0.00 | -0.00 | +0.01 | +0.21 | +0.00 | -0.01 |

**k = 50,000**

| ranking | cov_mean_dist | cov_p95_dist | covered_04 | property_shift | redundancy | scaffold_share |
|---|---|---|---|---|---|---|
| Fixed ranking | -0.05 | -0.01 | -0.42 | -28.16 | +0.05 | +0.13 |
| Live ranking | -0.06 | -0.05 | -0.58 | -15.86 | -0.13 | -0.32 |
| Stratified random | +0.00 | +0.00 | -0.01 | +0.22 | +0.00 | -0.00 |

![global](figures/global_metrics.png)

## Viewports

**screen_coverage, budget 2,000** (columns = zoom level)

| ranking | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Fixed ranking | -0.11 | +0.07 | +0.13 | +0.19 | +0.12 |
| Live ranking | -0.15 | -0.41 | -0.43 | -0.41 | -0.22 |
| Stratified random | +0.03 | +0.02 | +0.01 | +0.00 | +0.00 |

**density_fidelity, budget 2,000** (columns = zoom level)

| ranking | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Fixed ranking | -3.69 | -2.02 | -1.09 | -0.60 | -0.27 |
| Live ranking | -0.04 | -0.30 | -0.21 | -0.09 | +0.02 |
| Stratified random | +0.12 | +0.04 | +0.01 | +0.00 | +0.00 |

**view_scaffold_share, budget 2,000** (columns = zoom level)

| ranking | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Fixed ranking | -0.28 | +0.04 | +0.07 | +0.13 | +0.19 |
| Live ranking | -0.88 | -0.88 | -0.71 | -0.55 | -0.32 |
| Stratified random | -0.01 | -0.00 | -0.00 | -0.00 | -0.00 |

![viewports](figures/viewport_gap.png)

## Metrics

- `cov_mean_dist` (lower is better): Mean Tanimoto distance to nearest shown
- `cov_p95_dist` (lower is better): 95th-percentile Tanimoto distance to nearest shown
- `covered_04` (higher is better): Share with a shown neighbour (Tanimoto ≥ 0.4)
- `redundancy` (lower is better): Mean Tanimoto to nearest other shown molecule
- `scaffold_share` (higher is better): Scaffolds found / most possible
- `property_shift` (lower is better): Property distribution shift (W1 / std)
- `screen_coverage` (higher is better): Occupied screen cells reached / most possible
- `density_fidelity` (higher is better): Spearman of shown vs full density per cell
- `view_scaffold_share` (higher is better): Scaffolds in view found / most possible
