# Ranking benchmark: zinc10k

10,000 molecules, 7,881 scaffolds. Rankings: Live ranking, Fixed ranking, Tanimoto diversity, Tanimoto coverage, Tanimoto herding, Embedding herding, Embedding typicality, Stratified random, Shuffled.

Scores are **gap closed** against the mean of 10 shuffled orders: 0 = no better than random,
1 = ideal value, negative = worse than random. MACCS rankings see only MACCS bits; Tanimoto
rankings see ECFP4, so for them the ECFP4 columns (`cov_*`, `covered_04`, `redundancy`) are their own
space and only the atom-pair columns (`ap_*`) are held out. Coverage and redundancy are measured in
ECFP4 and atom-pair Tanimoto, chemistry in Bemis–Murcko scaffolds, distribution in
RDKit properties (mw, logp, tpsa, hbd, hba, rot_bonds, rings, fsp3, qed), and screen metrics on a 48×48
grid inside 161 random viewports.

## Summary (mean gap closed over all k / viewports)

| ranking | ap_mean_dist | ap_p95_dist | cov_mean_dist | cov_p95_dist | covered_04 | density_fidelity | model_r2 | property_shift | redundancy | scaffold_share | screen_coverage | view_scaffold_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Embedding herding | +0.00 | +0.00 | +0.00 | -0.00 | +0.01 | +0.02 | -0.00 | +0.29 | +0.02 | -0.03 | +0.01 | +0.01 |
| Embedding typicality | -0.04 | -0.10 | -0.02 | -0.03 | -0.06 | -0.31 | -0.11 | -11.01 | -0.15 | +0.73 | -0.48 | +0.48 |
| Fixed ranking | -0.03 | -0.00 | -0.03 | -0.00 | -0.03 | -0.36 | -0.26 | -3.20 | +0.12 | +0.07 | +0.14 | +0.07 |
| Live ranking | -0.03 | -0.00 | -0.03 | -0.00 | -0.03 | -0.36 | -0.26 | -3.20 | +0.12 | +0.07 | +0.14 | +0.07 |
| Stratified random | -0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.04 | -0.01 | +0.06 | +0.01 | -0.07 | +0.04 | +0.02 |
| Tanimoto coverage | +0.01 | +0.01 | +0.03 | +0.01 | +0.08 | +0.02 | -0.01 | -1.66 | -0.03 | -0.40 | +0.00 | -0.20 |
| Tanimoto diversity | -0.02 | +0.01 | -0.04 | +0.00 | -0.06 | -0.37 | -0.31 | -3.95 | +0.28 | -0.29 | +0.02 | -0.01 |
| Tanimoto herding | +0.01 | +0.00 | +0.02 | +0.01 | +0.04 | +0.04 | +0.00 | -0.07 | +0.01 | -0.08 | +0.04 | -0.00 |

Reading the numbers: for `property_shift` random order is already close to ideal, so gap closed
equals 1 − (shift / random shift): −14 means 15× the shift of a random sample. Values below −1
are coloured as −1 in the heatmap.

Mean z-score against the shuffle spread (|z| > 2 is outside random variation):

| ranking | ap_mean_dist | ap_p95_dist | cov_mean_dist | cov_p95_dist | covered_04 | density_fidelity | model_r2 | property_shift | redundancy | scaffold_share | screen_coverage | view_scaffold_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Embedding herding | -0.1 | +1.0 | -0.0 | -0.1 | +0.4 | +0.1 | -0.2 | +1.6 | +1.4 | -0.1 | -0.0 | +0.3 |
| Embedding typicality | -5.8 | -27.2 | -2.7 | -14.4 | -3.9 | -9.4 | -5.4 | -55.2 | -11.1 | +7.3 | -10.5 | +7.0 |
| Fixed ranking | -6.2 | -0.5 | -5.7 | -2.5 | -3.8 | -12.9 | -12.6 | -16.5 | +9.3 | +1.0 | +4.7 | +1.7 |
| Live ranking | -6.2 | -0.5 | -5.7 | -2.5 | -3.8 | -12.9 | -12.6 | -16.5 | +9.3 | +1.0 | +4.7 | +1.7 |
| Stratified random | -0.1 | +0.1 | -0.0 | +0.6 | +0.1 | +0.9 | -0.4 | +0.2 | +0.7 | -0.1 | +1.0 | +0.3 |
| Tanimoto coverage | +1.6 | +2.3 | +5.2 | +3.4 | +7.7 | +1.7 | -0.7 | -8.7 | -1.7 | -2.7 | -0.4 | -2.4 |
| Tanimoto diversity | -5.3 | +2.4 | -10.1 | -0.6 | -6.1 | -12.6 | -14.3 | -21.4 | +19.3 | -0.4 | +0.7 | +0.5 |
| Tanimoto herding | +1.2 | +1.1 | +3.4 | +2.1 | +4.1 | +1.3 | +0.3 | -0.4 | +1.1 | +0.0 | +0.4 | -0.2 |

![summary](figures/summary_heatmap.png)

## Top-k prefixes

**k = 1,000**

| ranking | ap_mean_dist | ap_p95_dist | cov_mean_dist | cov_p95_dist | covered_04 | model_r2 | property_shift | redundancy | scaffold_share |
|---|---|---|---|---|---|---|---|---|---|
| Embedding herding | -0.01 | -0.00 | -0.01 | +0.00 | -0.01 | -0.00 | +0.16 | +0.01 | -0.00 |
| Embedding typicality | -0.03 | -0.10 | -0.02 | -0.04 | -0.03 | -0.11 | -12.61 | -0.16 | +0.68 |
| Fixed ranking | -0.04 | -0.00 | -0.04 | -0.01 | -0.07 | -0.28 | -4.28 | +0.12 | -0.05 |
| Live ranking | -0.04 | -0.00 | -0.04 | -0.01 | -0.07 | -0.28 | -4.28 | +0.12 | -0.05 |
| Stratified random | -0.00 | -0.00 | -0.00 | +0.00 | +0.00 | -0.00 | +0.04 | +0.01 | -0.01 |
| Tanimoto coverage | +0.01 | +0.01 | +0.03 | +0.00 | +0.10 | +0.04 | -2.32 | -0.07 | -0.45 |
| Tanimoto diversity | -0.02 | +0.01 | -0.04 | +0.00 | -0.08 | -0.22 | -4.40 | +0.21 | -0.12 |
| Tanimoto herding | +0.00 | +0.00 | +0.01 | +0.00 | +0.05 | -0.01 | -0.32 | -0.01 | -0.05 |

![global](figures/global_metrics.png)

## Viewports

**screen_coverage, budget 2,000** (columns = zoom level)

| ranking | 1 | 2 | 4 |
|---|---|---|---|
| Embedding herding | +0.13 | +0.01 | +0.02 |
| Embedding typicality | -1.53 | -0.53 | -0.16 |
| Fixed ranking | +0.21 | +0.22 | +0.11 |
| Live ranking | +0.21 | +0.22 | +0.11 |
| Stratified random | +0.03 | +0.03 | +0.01 |
| Tanimoto coverage | +0.13 | -0.00 | +0.01 |
| Tanimoto diversity | +0.13 | +0.11 | +0.03 |
| Tanimoto herding | +0.21 | +0.01 | +0.02 |

**density_fidelity, budget 2,000** (columns = zoom level)

| ranking | 1 | 2 | 4 |
|---|---|---|---|
| Embedding herding | +0.08 | -0.01 | -0.02 |
| Embedding typicality | -1.35 | -0.47 | -0.12 |
| Fixed ranking | -1.08 | -0.41 | -0.17 |
| Live ranking | -1.08 | -0.41 | -0.17 |
| Stratified random | +0.12 | +0.04 | +0.00 |
| Tanimoto coverage | -0.06 | +0.04 | +0.00 |
| Tanimoto diversity | -1.07 | -0.42 | -0.15 |
| Tanimoto herding | +0.07 | +0.05 | -0.00 |

**view_scaffold_share, budget 2,000** (columns = zoom level)

| ranking | 1 | 2 | 4 |
|---|---|---|---|
| Embedding herding | +0.03 | +0.03 | +0.07 |
| Embedding typicality | +0.46 | +0.46 | +0.36 |
| Fixed ranking | +0.07 | +0.08 | +0.13 |
| Live ranking | +0.07 | +0.08 | +0.13 |
| Stratified random | +0.03 | +0.02 | +0.02 |
| Tanimoto coverage | -0.22 | -0.11 | +0.03 |
| Tanimoto diversity | -0.01 | -0.01 | +0.15 |
| Tanimoto herding | +0.03 | -0.01 | +0.03 |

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
