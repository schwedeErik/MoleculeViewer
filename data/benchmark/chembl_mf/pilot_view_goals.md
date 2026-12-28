# The three sliders of a rearranged view (chembl_mf)

"Move similar ones together" has a slider for each goal: similar molecules side by side (``near``),
an overall arrangement by similarity (``overall``), and dots that stay near their place on the map
(``stay``). Each sets the strength of one pull in ``frontend/src/untangle/layout.ts``, from 8 times
weaker to 8 times stronger than in the middle. The goals compete, so only the differences count.

Views and the measures ``together`` and ``move`` are those of ``pilot_view_layout``, ``triples`` that
of ``pilot_view_global``. A slider's own measure: ``near``: together, ``overall``: triples, ``stay``:
move (less is better). Layouts are stopped at round 100.

The factor 8 was chosen on views of the set ``earlier``. Fixed before the first run on the 24 views
of ``new``:

* A slider works if its own measure gets better with each of the four steps from 0 to 1 (means over
  the views, the other two in the middle), and from 0 to 1 in at least 22 of the 24 views.
* Changing a slider while the dots move works if 100 rounds after a change at round 200 (from all in
  the middle) each measure is on average within 2 points of a layout that had this setting from the start.
## Results

Means over the 24 new views.

| sliders | together | triples | move (median) |
|---|---|---|---|
| map | 26.4% | 56.3% | 0.0% |
| all 0.5 | 49.5% | 62.8% | 13.8% |
| near 0 | 32.2% | 61.2% | 8.8% |
| near 0.25 | 45.4% | 61.8% | 10.4% |
| near 0.75 | 50.6% | 62.9% | 15.0% |
| near 1 | 51.2% | 60.7% | 11.5% |
| overall 0 | 50.1% | 58.6% | 6.8% |
| overall 0.25 | 50.4% | 60.3% | 9.4% |
| overall 0.75 | 46.2% | 65.1% | 18.1% |
| overall 1 | 40.4% | 67.4% | 21.5% |
| stay 0 | 47.7% | 66.6% | 24.1% |
| stay 0.25 | 48.4% | 65.3% | 20.5% |
| stay 0.75 | 46.5% | 59.9% | 7.2% |
| stay 1 | 38.1% | 58.2% | 3.7% |
| near 0, live | 32.6% | 61.2% | 8.7% |
| overall 1, live | 40.7% | 67.2% | 21.3% |
| stay 0, live | 47.7% | 66.2% | 23.8% |
| stay 1, live | 38.2% | 58.2% | 3.7% |

## Decision

* `near`: together better by +13.2, +4.1, +1.1, +0.6 points per step, from 0 to 1 in 24 of 24 views: **PASS**
* `overall`: triples better by +1.7, +2.5, +2.2, +2.3 points per step, from 0 to 1 in 24 of 24 views: **PASS**
* `stay`: move better by +3.6, +6.7, +6.5, +3.6 points per step, from 0 to 1 in 24 of 24 views: **PASS**
* change to `near 0` while running: together +0.4, triples -0.0, move -0.0 points against the same setting from the start: **PASS**
* change to `overall 1` while running: together +0.4, triples -0.1, move -0.2 points against the same setting from the start: **PASS**
* change to `stay 0` while running: together -0.0, triples -0.3, move -0.3 points against the same setting from the start: **PASS**
* change to `stay 1` while running: together +0.1, triples -0.0, move +0.0 points against the same setting from the start: **PASS**
