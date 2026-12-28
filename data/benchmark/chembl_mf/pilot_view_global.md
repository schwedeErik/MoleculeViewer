# Large-scale structure of a rearranged view (chembl_mf)

The viewer's "Move similar ones together" keeps the arrangement of the map, which says little about
how similar the groups in a view are. Its layout can now also pull molecules at a medium distance
together, the mid-near pairs of PaCMAP (Wang et al. 2021, https://jmlr.org/papers/v22/20-1061.html).
The settings, run with the viewer's own code (``frontend/src/untangle/layout.ts``):

* ``viewer, map``: no mid-near pull, as before
* ``viewer, between``: with it, and the same spring back to the map
* ``viewer, similar``: with it, and a weaker spring

Compared with ``fresh umap`` (umap-learn, defaults) and ``pacmap``: PaCMAP with its default
settings, written again in NumPy from the formulas and weights of its published code, because the
package is not installed here. Its one difference: a molecule can draw the same mid-near partner
twice. All get the 64-number vectors the browser loads.

Views and the measures ``together``, ``move`` and ``order`` are those of ``pilot_view_layout``.
Larger scales are judged against the 64-number vectors:

* ``near 150``: share of a molecule's 150 most similar molecules that are among its 150 nearest dots
* ``triples``: for random triples, how often the molecule more similar to the first one is also
  nearer to it (50% is chance); PaCMAP's own measure for global structure

The settings were chosen on views of the set ``earlier``. Fixed before the first run on the 24
views of ``new``, for layouts stopped at round 100 and 95% bootstrap intervals over the 12 places:

* ``between`` is good if its ``triples`` are less than 2 points below ``fresh umap``, its
  ``together`` less than 1 point below ``viewer, map`` (both: whole interval), and it moves the
  dots at most half as far as ``fresh umap``.
* ``similar`` is good if its ``triples`` are less than 2 points below ``pacmap``, its ``together``
  less than 1 point below ``pacmap`` (both: whole interval), and it moves the dots less.

## Results

Means over the 24 new views.

| layout | together | near 150 | triples | move (median) | order |
|---|---|---|---|---|---|
| map | 26.4% | 28.6% | 56.3% | 0.0% | 100.0% |
| viewer, map, round 100 | 49.6% | 34.7% | 57.1% | 5.2% | 93.5% |
| viewer, between, round 20 | 48.4% | 38.9% | 62.4% | 12.4% | 86.9% |
| viewer, between, round 100 | 49.5% | 41.1% | 62.8% | 13.8% | 85.1% |
| viewer, between, round 400 | 50.2% | 41.6% | 62.9% | 14.2% | 84.6% |
| viewer, similar, round 100 | 47.8% | 45.7% | 66.3% | 23.4% | 75.5% |
| fresh umap | 52.2% | 48.4% | 65.8% | 35.8% | 60.7% |
| pacmap | 46.8% | 46.9% | 67.3% | 36.2% | 60.9% |

## Decision

Differences in points, with 95% intervals:

* `between`: triples -2.9 (-4.3 to -1.7) against `fresh umap`; together -0.1 (-1.5 to +1.4) against `viewer, map, round 100`; 39% of the movement of `fresh umap`: **FAIL**
* `similar`: triples -0.9 (-2.3 to +0.4) against `pacmap`; together +1.0 (+0.7 to +1.2) against `pacmap`; 65% of the movement of `pacmap`: **FAIL**
