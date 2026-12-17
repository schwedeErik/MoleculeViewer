# Ranking benchmark: zinc250k

249,455 molecules, 129,959 scaffolds. Rankings: Live ranking, Fixed ranking, Tanimoto diversity, Tanimoto coverage, Tanimoto herding, Embedding herding, Embedding typicality, Stratified random, Shuffled.

Scores are **gap closed** against the mean of 8 shuffled orders: 0 = no better than random,
1 = ideal value, negative = worse than random. MACCS rankings see only MACCS bits; Tanimoto
rankings see ECFP4, so for them the ECFP4 columns (`cov_*`, `covered_04`, `redundancy`) are their own
space and only the atom-pair columns (`ap_*`) are held out. Coverage and redundancy are measured in
ECFP4 and atom-pair Tanimoto, chemistry in Bemis–Murcko scaffolds, distribution in
RDKit properties (mw, logp, tpsa, hbd, hba, rot_bonds, rings, fsp3, qed), and screen metrics on a 48×48
grid inside 161 random viewports.

## Summary (mean gap closed over all k / viewports)

| ranking | ap_mean_dist | ap_p95_dist | cov_mean_dist | cov_p95_dist | covered_04 | density_fidelity | model_r2 | property_shift | redundancy | scaffold_share | screen_coverage | view_scaffold_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Embedding herding | +0.01 | +0.00 | +0.01 | +0.00 | +0.00 | -0.01 | +0.01 | +0.24 | +0.02 | +0.02 | +0.01 | -0.01 |
| Embedding typicality | -0.07 | -0.14 | -0.07 | -0.07 | -0.66 | -1.55 | -0.23 | -38.28 | -0.35 | +0.16 | -0.41 | +0.06 |
| Fixed ranking | -0.06 | -0.03 | -0.06 | -0.03 | -0.23 | -1.83 | -0.53 | -14.09 | +0.05 | -0.07 | +0.13 | +0.01 |
| Live ranking | -0.01 | -0.01 | -0.01 | -0.02 | -0.17 | -0.36 | -0.02 | -6.55 | -0.18 | -0.56 | -0.50 | -0.68 |
| Stratified random | -0.00 | +0.00 | +0.00 | +0.00 | -0.00 | +0.04 | +0.00 | +0.16 | +0.01 | +0.05 | +0.02 | +0.01 |
| Tanimoto coverage | +0.01 | +0.01 | +0.03 | +0.01 | +0.20 | -0.03 | -0.02 | -7.23 | +0.01 | -0.57 | -0.02 | -0.41 |
| Tanimoto diversity | -0.05 | -0.01 | -0.08 | -0.01 | -0.15 | -0.82 | -0.51 | -12.79 | +0.35 | -0.65 | +0.03 | +0.01 |
| Tanimoto herding | +0.01 | +0.00 | +0.03 | +0.01 | +0.11 | +0.04 | +0.00 | -1.28 | +0.05 | -0.32 | +0.00 | -0.18 |

Reading the numbers: for `property_shift` random order is already close to ideal, so gap closed
equals 1 − (shift / random shift): −14 means 15× the shift of a random sample. Values below −1
are coloured as −1 in the heatmap.

Mean z-score against the shuffle spread (|z| > 2 is outside random variation):

| ranking | ap_mean_dist | ap_p95_dist | cov_mean_dist | cov_p95_dist | covered_04 | density_fidelity | model_r2 | property_shift | redundancy | scaffold_share | screen_coverage | view_scaffold_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Embedding herding | +1.0 | +0.6 | +0.9 | +0.7 | +0.4 | -0.3 | +0.6 | +1.4 | +2.3 | -0.0 | +0.6 | -0.1 |
| Embedding typicality | -19.1 | -35.9 | -21.5 | -28.3 | -24.9 | -52.9 | -40.4 | -166.5 | -36.8 | +9.6 | -22.1 | +1.2 |
| Fixed ranking | -22.0 | -7.0 | -25.8 | -13.1 | -19.5 | -70.7 | -33.6 | -66.2 | +5.8 | +7.6 | +10.3 | +7.8 |
| Live ranking | +2.4 | -2.6 | +3.2 | -3.1 | +0.7 | -12.1 | -5.6 | -28.7 | -26.4 | -27.2 | -33.8 | -40.2 |
| Stratified random | +0.1 | +0.1 | +0.3 | +0.3 | +0.0 | +1.0 | +0.2 | +0.8 | +0.7 | +0.2 | +1.0 | +0.1 |
| Tanimoto coverage | +3.1 | +2.8 | +12.2 | +4.2 | +12.6 | +2.1 | -2.7 | -31.5 | -0.5 | -14.6 | -2.2 | -19.4 |
| Tanimoto diversity | -19.4 | -1.9 | -36.0 | -8.0 | -22.7 | -26.5 | -26.5 | -64.5 | +38.0 | +5.7 | +2.4 | +8.8 |
| Tanimoto herding | +2.2 | +1.0 | +10.3 | +3.1 | +9.8 | +2.9 | +0.8 | -6.9 | +5.1 | -3.7 | -0.1 | -5.0 |

![summary](figures/summary_heatmap.png)

## Top-k prefixes

**k = 1,000**

| ranking | ap_mean_dist | ap_p95_dist | cov_mean_dist | cov_p95_dist | covered_04 | model_r2 | property_shift | redundancy | scaffold_share |
|---|---|---|---|---|---|---|---|---|---|
| Embedding herding | +0.00 | -0.00 | +0.00 | -0.00 | +0.01 | +0.01 | +0.41 | +0.03 | -0.04 |
| Embedding typicality | -0.04 | -0.13 | -0.04 | -0.05 | -0.06 | -0.18 | -13.48 | -0.45 | +0.27 |
| Fixed ranking | -0.06 | -0.05 | -0.07 | -0.03 | -0.10 | -0.79 | -7.85 | +0.04 | -0.20 |
| Live ranking | +0.02 | +0.01 | +0.02 | +0.01 | +0.09 | +0.04 | -2.14 | -0.17 | -0.46 |
| Stratified random | +0.00 | +0.00 | +0.00 | +0.00 | -0.00 | -0.01 | +0.22 | +0.01 | +0.06 |
| Tanimoto coverage | +0.00 | +0.01 | +0.02 | +0.00 | +0.08 | -0.02 | -1.52 | +0.03 | -0.68 |
| Tanimoto diversity | -0.06 | -0.02 | -0.10 | -0.03 | -0.13 | -0.92 | -9.71 | +0.48 | -0.39 |
| Tanimoto herding | +0.00 | +0.00 | +0.02 | +0.01 | +0.08 | +0.04 | -0.78 | +0.08 | -0.35 |

**k = 10,000**

| ranking | ap_mean_dist | ap_p95_dist | cov_mean_dist | cov_p95_dist | covered_04 | model_r2 | property_shift | redundancy | scaffold_share |
|---|---|---|---|---|---|---|---|---|---|
| Embedding herding | +0.00 | -0.00 | +0.00 | +0.00 | -0.02 | -0.00 | +0.13 | +0.02 | -0.01 |
| Embedding typicality | -0.08 | -0.18 | -0.08 | -0.09 | -0.59 | -0.36 | -36.88 | -0.25 | +0.17 |
| Fixed ranking | -0.07 | -0.03 | -0.07 | -0.03 | -0.53 | -0.26 | -15.53 | +0.03 | +0.01 |
| Live ranking | +0.00 | -0.02 | -0.01 | -0.02 | -0.07 | -0.04 | -6.86 | -0.25 | -0.71 |
| Stratified random | +0.00 | -0.00 | +0.00 | -0.00 | +0.00 | +0.01 | +0.20 | +0.00 | -0.01 |
| Tanimoto coverage | +0.02 | +0.01 | +0.05 | +0.02 | +0.26 | -0.03 | -9.66 | -0.05 | -0.51 |
| Tanimoto diversity | -0.04 | -0.01 | -0.07 | -0.00 | -0.69 | -0.13 | -13.29 | +0.25 | +0.14 |
| Tanimoto herding | +0.02 | -0.00 | +0.04 | +0.01 | +0.20 | +0.01 | -2.66 | +0.01 | -0.15 |

**k = 50,000**

| ranking | ap_mean_dist | ap_p95_dist | cov_mean_dist | cov_p95_dist | covered_04 | model_r2 | property_shift | redundancy | scaffold_share |
|---|---|---|---|---|---|---|---|---|---|
| Embedding herding | +0.03 | +0.01 | +0.03 | +0.01 | +0.07 | +0.00 | +0.33 | +0.00 | +0.00 |
| Embedding typicality | -0.13 | -0.18 | -0.11 | -0.12 | -1.65 | -0.23 | -90.53 | -0.13 | +0.11 |
| Fixed ranking | -0.05 | -0.00 | -0.05 | -0.01 | -0.43 | -0.06 | -28.30 | +0.05 | +0.13 |
| Live ranking | -0.05 | -0.04 | -0.06 | -0.05 | -0.59 | -0.04 | -15.94 | -0.13 | -0.32 |
| Stratified random | -0.00 | -0.00 | -0.00 | +0.00 | -0.01 | +0.00 | +0.22 | +0.00 | +0.00 |
| Tanimoto coverage | +0.02 | +0.02 | +0.05 | +0.03 | +0.34 | -0.01 | -19.55 | +0.01 | -0.15 |
| Tanimoto diversity | -0.03 | +0.00 | -0.05 | +0.02 | -0.01 | -0.03 | -20.07 | +0.08 | +0.12 |
| Tanimoto herding | +0.02 | +0.01 | +0.04 | +0.01 | +0.17 | +0.01 | -1.97 | +0.03 | -0.01 |

![global](figures/global_metrics.png)

## Viewports

**screen_coverage, budget 2,000** (columns = zoom level)

| ranking | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Embedding herding | -0.02 | +0.02 | +0.01 | +0.01 | -0.00 |
| Embedding typicality | -0.70 | -0.43 | -0.27 | -0.14 | -0.08 |
| Fixed ranking | -0.13 | +0.07 | +0.13 | +0.19 | +0.12 |
| Live ranking | -0.17 | -0.41 | -0.43 | -0.41 | -0.22 |
| Stratified random | +0.02 | +0.02 | +0.01 | +0.00 | +0.00 |
| Tanimoto coverage | +0.02 | -0.02 | -0.04 | -0.03 | -0.01 |
| Tanimoto diversity | -0.07 | +0.01 | +0.04 | +0.05 | +0.01 |
| Tanimoto herding | +0.05 | +0.01 | -0.02 | -0.01 | +0.01 |

**density_fidelity, budget 2,000** (columns = zoom level)

| ranking | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Embedding herding | -0.05 | -0.00 | -0.02 | +0.00 | +0.01 |
| Embedding typicality | -2.27 | -1.27 | -0.70 | -0.36 | -0.13 |
| Fixed ranking | -3.74 | -2.02 | -1.08 | -0.60 | -0.27 |
| Live ranking | -0.05 | -0.30 | -0.21 | -0.09 | +0.02 |
| Stratified random | +0.11 | +0.04 | +0.02 | +0.00 | +0.00 |
| Tanimoto coverage | -0.09 | -0.03 | +0.04 | +0.07 | +0.02 |
| Tanimoto diversity | -1.94 | -0.98 | -0.38 | -0.16 | -0.06 |
| Tanimoto herding | +0.05 | +0.06 | +0.05 | +0.04 | +0.02 |

**view_scaffold_share, budget 2,000** (columns = zoom level)

| ranking | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Embedding herding | -0.03 | -0.04 | -0.00 | +0.01 | +0.00 |
| Embedding typicality | +0.29 | +0.12 | +0.01 | -0.06 | +0.02 |
| Fixed ranking | -0.28 | +0.04 | +0.07 | +0.13 | +0.19 |
| Live ranking | -0.87 | -0.88 | -0.71 | -0.54 | -0.32 |
| Stratified random | -0.00 | -0.00 | -0.00 | +0.00 | +0.00 |
| Tanimoto coverage | -0.59 | -0.61 | -0.41 | -0.21 | -0.03 |
| Tanimoto diversity | -0.28 | +0.14 | +0.14 | +0.13 | +0.17 |
| Tanimoto herding | -0.37 | -0.27 | -0.13 | -0.02 | +0.03 |

![viewports](figures/viewport_gap.png)

## Metrics

- `cov_mean_dist` (lower is better): Mean Tanimoto distance to nearest shown
- `cov_p95_dist` (lower is better): 95th-percentile Tanimoto distance to nearest shown
- `covered_04` (higher is better): Share with a shown neighbour (Tanimoto ≥ 0.4)
- `ap_mean_dist` (lower is better): Mean atom-pair Tanimoto distance to nearest shown
- `ap_p95_dist` (lower is better): 95th-percentile atom-pair distance to nearest shown
- `redundancy` (lower is better): Mean Tanimoto to nearest other shown molecule
- `scaffold_share` (higher is better): Scaffolds found / most possible
- `property_shift` (lower is better): Property distribution shift (W1 / std)
- `model_r2` (higher is better): R² of a model trained on the top k (logP, TPSA, QED)
- `ae_mean_err` (lower is better): Autoencoder trained on top k: mean reconstruction error (atom pairs)
- `ae_p95_err` (lower is better): Autoencoder trained on top k: 95th-percentile reconstruction error
- `screen_coverage` (higher is better): Occupied screen cells reached / most possible
- `density_fidelity` (higher is better): Spearman of shown vs full density per cell
- `view_scaffold_share` (higher is better): Scaffolds in view found / most possible
