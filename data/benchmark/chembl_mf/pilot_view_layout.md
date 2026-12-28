# View layout pilot (chembl_mf)

The viewer's "Move similar ones together" lays out the (at most 2,000) molecules on screen again
from their vectors. It starts from the map and a spring pulls every dot back towards its old
place. This pilot measures what the spring costs and what it saves, on random views of the map:

* ``map``: the map as it is
* ``ours``: the viewer's own code (``frontend/src/untangle/layout.ts``, spring 0.3)
* ``spring s``: the same code with another spring; ``spring 0`` has none
* ``umap from map``: umap-learn, started from the map positions
* ``fresh umap``: umap-learn with its default (spectral) start

All get the same input: the 64-number vectors the browser loads and their exact 15 nearest
neighbours. A view is a square around a random molecule with 2,000 or 20,000 molecules in it, of
which the viewer shows the first 2,000 in random order.

Measures per view, averaged over three random seeds:

* ``together``: share of a molecule's 15 most similar molecules (cosine on the full 768-D
  embeddings, among the 2,000) that are also among its 15 nearest dots
* ``move``: median distance between a dot's old and new place, in % of the view's width
* ``order``: for random pairs of dots, how often left/right and above/below stay as they were
  (50% is chance)

A umap-learn layout has no fixed place on screen. It is turned, mirrored, shifted and scaled to the
map's spread so that it fits the map as well as possible, which favours it. The viewer's layouts
are taken as they are.

Fixed before the first run, for the views of ``new`` (never used to choose a setting): the spring
is worth it if ``ours`` reaches at least 80% of the gain in ``together`` that ``fresh umap`` has
over the map, with at most half its ``move``.

## `new` views, 2,000 in view (12 views)

| layout | together | move (median) | move (90th percentile) | order |
|---|---|---|---|---|
| map | 27.5% | 0.0% | 0.0% | 100.0% |
| spring 1 | 45.5% | 2.1% | 4.8% | 96.9% |
| **spring 0.3 (ours)** | 51.6% | 4.0% | 8.7% | 94.6% |
| spring 0.1 | 54.3% | 6.4% | 14.2% | 91.6% |
| spring 0.03 | 54.8% | 10.1% | 21.8% | 87.3% |
| spring 0 | 54.4% | 14.9% | 29.2% | 82.3% |
| umap from map | 59.2% | 23.3% | 44.0% | 75.6% |
| fresh umap | 59.3% | 36.6% | 71.4% | 59.7% |

## `new` views, 20,000 in view (12 views)

| layout | together | move (median) | move (90th percentile) | order |
|---|---|---|---|---|
| map | 25.2% | 0.0% | 0.0% | 100.0% |
| spring 1 | 34.5% | 2.0% | 4.4% | 97.5% |
| **spring 0.3 (ours)** | 39.6% | 4.7% | 9.9% | 94.6% |
| spring 0.1 | 41.3% | 9.3% | 18.8% | 90.0% |
| spring 0.03 | 40.8% | 17.7% | 34.8% | 81.9% |
| spring 0 | 39.3% | 26.5% | 47.1% | 72.3% |
| umap from map | 45.0% | 32.5% | 63.8% | 65.4% |
| fresh umap | 45.2% | 36.5% | 69.1% | 61.4% |

## `new` views, both zoom levels (24 views)

| layout | together | move (median) | move (90th percentile) | order |
|---|---|---|---|---|
| map | 26.4% | 0.0% | 0.0% | 100.0% |
| spring 1 | 40.0% | 2.0% | 4.6% | 97.2% |
| **spring 0.3 (ours)** | 45.6% | 4.3% | 9.3% | 94.6% |
| spring 0.1 | 47.8% | 7.8% | 16.5% | 90.8% |
| spring 0.03 | 47.8% | 13.9% | 28.3% | 84.6% |
| spring 0 | 46.8% | 20.7% | 38.2% | 77.3% |
| umap from map | 52.1% | 27.9% | 53.9% | 70.5% |
| fresh umap | 52.2% | 36.6% | 70.3% | 60.6% |

## `earlier` views, 2,000 in view (6 views)

| layout | together | move (median) | move (90th percentile) | order |
|---|---|---|---|---|
| map | 31.9% | 0.0% | 0.0% | 100.0% |
| spring 1 | 47.2% | 1.7% | 4.1% | 97.2% |
| **spring 0.3 (ours)** | 51.9% | 3.2% | 7.6% | 95.2% |
| spring 0.1 | 54.3% | 5.5% | 12.8% | 92.4% |
| spring 0.03 | 54.7% | 9.1% | 20.6% | 88.0% |
| spring 0 | 54.7% | 13.2% | 26.8% | 83.1% |
| umap from map | 59.4% | 19.2% | 40.2% | 77.7% |
| fresh umap | 59.4% | 34.2% | 73.0% | 59.4% |

## `earlier` views, 20,000 in view (6 views)

| layout | together | move (median) | move (90th percentile) | order |
|---|---|---|---|---|
| map | 30.8% | 0.0% | 0.0% | 100.0% |
| spring 1 | 38.2% | 1.7% | 3.8% | 98.0% |
| **spring 0.3 (ours)** | 41.9% | 3.9% | 8.4% | 95.7% |
| spring 0.1 | 43.6% | 8.1% | 16.5% | 91.9% |
| spring 0.03 | 43.7% | 17.9% | 34.2% | 83.1% |
| spring 0 | 42.2% | 27.1% | 48.0% | 71.3% |
| umap from map | 47.7% | 34.7% | 66.3% | 64.0% |
| fresh umap | 47.7% | 38.3% | 72.9% | 59.0% |

## `earlier` views, both zoom levels (12 views)

| layout | together | move (median) | move (90th percentile) | order |
|---|---|---|---|---|
| map | 31.3% | 0.0% | 0.0% | 100.0% |
| spring 1 | 42.7% | 1.7% | 4.0% | 97.6% |
| **spring 0.3 (ours)** | 46.9% | 3.6% | 8.0% | 95.5% |
| spring 0.1 | 49.0% | 6.8% | 14.6% | 92.1% |
| spring 0.03 | 49.2% | 13.5% | 27.4% | 85.5% |
| spring 0 | 48.5% | 20.1% | 37.4% | 77.2% |
| umap from map | 53.5% | 27.0% | 53.2% | 70.9% |
| fresh umap | 53.6% | 36.2% | 73.0% | 59.2% |

## Decision

`ours` reaches 74% of the gain of `fresh umap` (needed: 80%) with 12% of its movement (allowed: 50%): **FAIL**.

Paired differences over the new views, `ours` minus the other, with 95% bootstrap intervals:

| compared with | together (points) | views where ours is higher | move (points) |
|---|---|---|---|
| map | +19.2 (+15.6 to +23.0) | 24 of 24 | +4.3 (+3.5 to +5.2) |
| spring 0 | -1.3 (-2.8 to +0.1) | 10 of 24 | -16.4 (-19.7 to -13.0) |
| umap from map | -6.5 (-8.0 to -5.2) | 1 of 24 | -23.6 (-26.7 to -20.2) |
| fresh umap | -6.7 (-8.1 to -5.3) | 1 of 24 | -32.3 (-34.5 to -30.1) |
