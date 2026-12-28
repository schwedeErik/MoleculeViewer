# View layout against DREAMS (chembl_mf)

DREAMS (Kury, Kobak, Damrich, TMLR 2026, https://arxiv.org/abs/2508.13747) is t-SNE with a pull
towards a reference layout. The authors use PCA or MDS as reference; here it is the map, so DREAMS
solves the same task as the viewer's "Move similar ones together". Views, input and measures are
those of ``pilot_view_layout``, whose results for the viewer's layout are read from its ``.json``.

DREAMS runs as published (branch ``tp``, tag ``tmlr``, openTSNE defaults) with three settings of
ours: exact neighbours, FFT-approximated repulsion, and the map as reference and, shrunk, as start. The published code needs one fix to run at all: ``fit`` passes an
argument ``X`` that the optimiser does not accept. It also multiplies the pull by lambda twice, so
its lambda is weaker than in the paper; the test covers many values, so this only shifts them.
A layout is scaled and turned to fit the map before its movement is measured, as for umap-learn.

The perplexity is chosen on ``earlier`` views (3 places, both zoom levels). Fixed before the first run on the ``new`` views:
DREAMS is the better layout if, at the movement of the viewer's layout (spring 0.3) in each view,
it brings more similar molecules together, with the 95% bootstrap interval over the 12 places
above 0. Values between two lambdas are interpolated; no movement at all gives the map.

Difference to the viewer's layout at equal movement on the earlier views, in points: perplexity 5: -1.3, perplexity 15: +1.4, perplexity 30: -0.1. Used: **15**.

## New views, 2,000 in view (12 views)

| layout | together | move (median) | order |
|---|---|---|---|
| map | 27.5% | 0.0% | 100.0% |
| viewer, spring 1 | 45.5% | 2.1% | 96.9% |
| viewer, spring 0.3 | 51.6% | 4.0% | 94.6% |
| viewer, spring 0.1 | 54.3% | 6.4% | 91.6% |
| DREAMS, lambda 0.45 | 55.2% | 4.3% | 94.4% |
| DREAMS, lambda 0.3 | 60.4% | 5.9% | 91.8% |
| DREAMS, lambda 0.2 | 62.3% | 7.4% | 89.9% |
| DREAMS, lambda 0.15 | 63.0% | 9.0% | 88.2% |
| DREAMS, lambda 0.1 | 63.8% | 12.0% | 85.2% |
| DREAMS, lambda 0 | 64.5% | 28.8% | 69.4% |
| umap from map | 59.2% | 23.3% | 75.6% |
| fresh umap | 59.3% | 36.6% | 59.7% |

## New views, 20,000 in view (12 views)

| layout | together | move (median) | order |
|---|---|---|---|
| map | 25.2% | 0.0% | 100.0% |
| viewer, spring 1 | 34.5% | 2.0% | 97.5% |
| viewer, spring 0.3 | 39.6% | 4.7% | 94.6% |
| viewer, spring 0.1 | 41.3% | 9.3% | 90.0% |
| DREAMS, lambda 0.45 | 39.8% | 4.0% | 95.0% |
| DREAMS, lambda 0.3 | 43.7% | 6.0% | 91.9% |
| DREAMS, lambda 0.2 | 45.6% | 7.9% | 89.4% |
| DREAMS, lambda 0.15 | 46.7% | 9.9% | 87.1% |
| DREAMS, lambda 0.1 | 47.9% | 15.9% | 81.1% |
| DREAMS, lambda 0 | 48.9% | 36.2% | 62.0% |
| umap from map | 45.0% | 32.5% | 65.4% |
| fresh umap | 45.2% | 36.5% | 61.4% |

## New views, both zoom levels (24 views)

| layout | together | move (median) | order |
|---|---|---|---|
| map | 26.4% | 0.0% | 100.0% |
| viewer, spring 1 | 40.0% | 2.0% | 97.2% |
| viewer, spring 0.3 | 45.6% | 4.3% | 94.6% |
| viewer, spring 0.1 | 47.8% | 7.8% | 90.8% |
| DREAMS, lambda 0.45 | 47.5% | 4.2% | 94.7% |
| DREAMS, lambda 0.3 | 52.0% | 6.0% | 91.9% |
| DREAMS, lambda 0.2 | 53.9% | 7.6% | 89.6% |
| DREAMS, lambda 0.15 | 54.9% | 9.5% | 87.7% |
| DREAMS, lambda 0.1 | 55.9% | 13.9% | 83.2% |
| DREAMS, lambda 0 | 56.7% | 32.5% | 65.7% |
| umap from map | 52.1% | 27.9% | 70.5% |
| fresh umap | 52.2% | 36.6% | 60.6% |

## At equal movement

DREAMS minus the viewer's layout, share brought together, in points:

| at the movement of | both zoom levels (95% interval) | views where DREAMS is higher | 2,000 in view | 20,000 in view |
|---|---|---|---|---|
| spring 1 | -2.0 (-3.8 to -0.0) | 8 of 24 | -2.8 | -1.1 |
| spring 0.3 | +1.8 (-0.4 to +4.1) | 17 of 24 | +2.1 | +1.6 |
| spring 0.1 | +5.7 (+4.9 to +6.6) | 24 of 24 | +6.5 | +4.9 |

By the rule fixed beforehand: **DREAMS is not shown to be better** at equal movement.

Time per view: DREAMS 73 s (one core, with 5 runs at a time), the viewer's layout 0.3 s.
