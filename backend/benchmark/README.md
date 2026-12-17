# Ranking benchmark

Which molecules should a map of chemical space draw first? A viewport can only
show a fraction of 250k–9M points, so every molecule gets a **rank** and the
renderer draws the lowest ranks in view up to a point budget.

This makes it a **prefix coreset** problem: not one subset of fixed size has to
be good, but *every* prefix of the order, because each zoom level and point
budget shows a different k. That is the less common requirement; most coreset
work (Sener & Savarese 2018; CRAIG; DeepCore) selects a single subset.

## How a ranking is judged

Every metric is normalised against random order and reported as **gap closed**:

    (value − random mean) / (ideal − random mean)

0 = no better than random, 1 = the ideal value, negative = worse than random.
Random order is scored over 10 shuffles, so each result also gets a **z-score**
against that spread; `|z| > 2` is outside random variation. Random order is a
strong baseline here, which matches what the coreset literature reports.

### Avoiding circularity

A ranking must not be scored in the representation it optimises. Each ranking
sees one representation, and the honest columns are the others:

| Ranking | Sees | Held out for it |
|---|---|---|
| `live`, `fixed` | MACCS (167 bits) | everything else |
| `tanimoto_*` | ECFP4 (2048 bits) | atom pairs (`ap_*`), scaffolds, properties |
| `embed_*` | MoLFormer embeddings | ECFP4, atom pairs, scaffolds, properties |
| `shuffled`, `stratified` | nothing / MACCS clusters | everything |

Properties and scaffolds are deliberately **never** inputs to any ranking. Adding
scaffolds to a ranking and then scoring scaffold diversity would be circular.

## Metrics

Global, on the top-k prefix (`metrics.py`):

| Name | Meaning |
|---|---|
| `cov_mean_dist`, `cov_p95_dist` | ECFP4 Tanimoto distance from a molecule to its nearest shown one |
| `covered_04` | share of molecules with a shown neighbour at Tanimoto ≥ 0.4 |
| `ap_mean_dist`, `ap_p95_dist` | the same in atom-pair space (held out for every ranking) |
| `redundancy` | mean Tanimoto between shown molecules — how much the prefix repeats itself |
| `scaffold_share` | distinct Bemis–Murcko scaffolds found / the most possible |
| `property_shift` | distribution shift of 9 RDKit properties (W1 / std) |
| `model_r2` | R² of a ridge model trained on the top k, predicting logP/TPSA/QED on a fixed held-out test set |
| `ae_mean_err`, `ae_p95_err` | autoencoder trained on the top k, scored on reconstructing the whole dataset (optional, see below) |

Per viewport, on a 16×16 screen grid inside random viewports at several zoom
levels and point budgets (`viewports.py`):

| Name | Meaning |
|---|---|
| `screen_coverage` | share of grid cells that get at least one point |
| `density_fidelity` | how well the drawn density matches the true density |
| `view_scaffold_share` | distinct scaffolds among the points drawn in that view |

The p95 variants matter for rare chemistry: a ranking can have a good mean while
leaving the odd corners of chemical space empty.

## Rankings

| Name | Idea | Coreset family |
|---|---|---|
| `live` | what is deployed on chemmaps.de: hierarchical FPS on MACCS, closest-to-centroid within clusters | geometric |
| `fixed` | the same, corrected to farthest-first within clusters and merged by coverage radius | geometric |
| `tanimoto_diversity` | ECFP4 farthest-point sampling inside pivot cells | geometric (k-center) |
| `tanimoto_coverage` | greedy facility location per cell | representativeness |
| `tanimoto_herding` | kernel herding with the Tanimoto kernel, inside pivot cells | distribution matching |
| `embed_herding` | kernel herding on MoLFormer embeddings, over the **whole dataset** | distribution matching |
| `embed_typicality` | most typical molecule first — the ablation that isolates herding's push-away term | — |
| `stratified` | random within MACCS k-means clusters, interleaved so every prefix is proportional | — |
| `shuffled` | random order; the baseline every score is normalised against | — |

Kernel herding (Chen, Welling & Smola 2010) is greedy MMD minimisation: it picks
the molecule that is typical of the set but unlike what is already shown. Its
promise is that MMD shrinks like 1/k rather than 1/√k for random sampling — but
only in the kernel's own space, which is why the held-out columns matter.

## Results so far

**ZINC 250k:** no fingerprint-based ranking beats random across the board; each
wins only on what it optimises. `tanimoto_herding` does least harm and is the
only one better than random on held-out atom-pair coverage (z 4–7 at k ≥ 2500)
and on zoomed-in density fidelity. It still loses on property match and scaffold
count at small k, because with 4096 pivot cells most cells contribute only their
first, most typical pick — and Tanimoto's bias towards molecules with fewer bits
makes those slightly smaller and simpler.

**ZINC 10k:** removing the cells fixes that. `embed_herding` is the first ranking
at least as good as random on every metric, and better on property match
(0.030 vs 0.052 at k = 500, z = 3.3). The typicality ablation confirms the
mechanism: without the push-away term the property shift is 11× worse than
random.

**Rejected:** the autoencoder measure. Training on the top k and reconstructing
the whole dataset sounds like a direct test of subset quality, but a subset drawn
from only 5 of 512 clusters scores just 5% worse than random (0.381 vs 0.363 at
k = 5000). Fingerprint bits are local substructures that can be learned from
almost any part of chemistry. It is kept behind `--stage ae` with the sanity
numbers in `autoencoder.py`; separating real rankings would need a model that
rebuilds whole molecules, such as a SMILES autoencoder.

## Running it

From `backend/`, with the database up:

```bash
python -m benchmark --dataset zinc250k                  # everything, one process
python -m benchmark --dataset zinc250k --quick 20000    # smoke test on a subset
python -m benchmark --dataset zinc250k --rankings embed_herding   # re-score one ranking
```

Stages, for running in parallel (see `slurm/README.md`):

| Stage | Needs | Does |
|---|---|---|
| `prepare` | Postgres | exports ids, live ranks, MACCS, SMILES and map coordinates into one file, so later stages need no database |
| `features` | CPU cores | ECFP4, atom pairs, scaffolds, RDKit properties |
| `embed` | GPU | MoLFormer-XL embeddings (~35/s on CPU, far faster on a V100) |
| `rank` | GPU | orders of the `embed_*` rankings (whole-dataset herding), cached so scoring only loads them |
| `score` | — | one array task per (ranking, seed); writes a part file each |
| `ae` | GPU | the optional autoencoder measure |
| `report` | — | merges every part present into `report.md`, CSVs and figures |

Each scored (ranking, seed) is written to `data/benchmark/<dataset>/parts/`, so
re-scoring one ranking keeps the rest and the report merges whatever exists.

## Adding a ranking

Write `def my_ranking(bundle, seed) -> np.ndarray` returning molecule indices,
best first, and add a `Ranking(...)` entry to `RANKINGS` in `rankings.py`. Use
`_cached` for anything expensive. Deterministic rankings get `seeds=(0,)`; random
ones get several so the report can show their spread. Only read representations
your ranking is allowed to see — `bundle.props` and `bundle.scaffold_id` are
scoring-only.

## Files

| File | Contents |
|---|---|
| `data.py` | dataset loading, feature computation and caching, `prepare_input` |
| `embeddings.py` | MoLFormer-XL embeddings (pinned model revision) |
| `metrics.py` | global metrics on top-k prefixes |
| `viewports.py` | viewport sampling and screen metrics |
| `rankings.py` | the rankings under test |
| `autoencoder.py` | the optional reconstruction measure, with its sanity check |
| `report.py` | normalisation against random, tables, figures, `report.md` |
| `slurm/` | cluster jobs and instructions |
