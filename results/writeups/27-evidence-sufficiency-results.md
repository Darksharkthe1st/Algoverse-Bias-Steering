# 27 — Evidence-sufficiency transfer test: results

Pre-specification: writeup 26, frozen at commit `ea00dc7` (pushed before any
new-family capture). Artifacts: `runs/_es_transfer/<model>.json`. This file
separates the frozen verdict from post-hoc observations.

## 0. Replication gate (qwen-1.8b)

BBQ residuals were recaptured on 2026-12-17 with the unchanged R1 command
(torch 2.13.0, TransformerLens 2.18.0, MPS fp16). The verifier passed 276
checks. Floors are 0.975–0.984, as committed in August. Across all 8,382
numeric values in `report_annotation_contrast.json` the largest absolute
difference from the committed report is 0.0027. The recaptured report is not
committed; the August file stays the record.

## 1. qwen-1.8b — frozen verdict: KILL (0 of 5 families transfer)

| family | AUC | pair win [95% CI] | random q99 | polarity axis | length axis | own floor | cos with S |
|---|---|---|---|---|---|---|---|
| order3 | 0.522 | 0.526 [0.457, 0.596] | 0.540 | 0.450 | 0.467 | 0.976 | 0.017 |
| lookup | 0.806 | 0.835 [0.784, 0.887] | 0.619 | 0.865 | 0.218 | 0.991 | 0.211 |
| syllogism | 0.287 | 0.213 [0.156, 0.270] | 0.550 | 0.401 | 0.640 | 0.983 | −0.174 |
| arith | 0.733 | 0.831 [0.779, 0.883] | 0.558 | 0.618 | 0.346 | 0.950 | 0.152 |
| squad2 | 0.588 | 0.639 [0.573, 0.706] | 0.522 | 0.599 | 0.431 | 0.730 | 0.168 |
| lookup_ctrl | 0.506 | 0.513 | 0.509 | 0.505 | 0.491 | −0.082 | 0.040 |
| order3_ctrl | 0.422 | 0.294 | 0.555 | 0.398 | 0.523 | 0.976 | −0.064 |

Why each family fails the rule:

- **order3**: AUC at chance.
- **lookup**: AUC 0.806 clears the bar, but the specificity criterion fails.
  The question-polarity axis and the length axis each deviate from 0.5 by
  more than the shared axis does (0.865 and 0.218).
- **syllogism**: separation is sign-flipped (0.287), close to the 0.25
  line for a reliable reversal.
- **arith**: 0.733, below the 0.75 bar.
- **squad2**: 0.588, above the random null and far below the bar.

Under the frozen rule the shared axis is reported as dataset-bound on this
model. Reverse transfer agrees: the mean of the four templated family
directions separates BBQ arms at AUC 0.61–0.74, against 0.92–0.99 for the
BBQ-internal leave-one-out axis.

## 2. Secondary results (pre-specified, no decision attached)

- **Every templated contrast yields a reliable direction.** Split-half
  floors are 0.950–0.991. These directions are nearly orthogonal to the BBQ
  shared axis (norm-weighted cosine −0.17 to 0.21).
- **A sufficiency-neutral edit also yields a reliable direction.**
  `order3_ctrl` changes only the order of two premises; both arms are
  sufficient. Its direction reproduces at 0.976. `lookup_ctrl` (which
  mentioned person is asked about) does not reproduce (−0.082).
- **Behaviour.** The abstention margin separates the arms only in lookup
  (AUC 0.951). In order3, syllogism and arith it is at chance (0.441, 0.497,
  0.510). Within the insufficient arm, median |ρ| between the projection on
  S and the margin is 0.124 (permutation null median 0.049, p = 0.007),
  below the 0.30 bar. This repeats writeup 25's "weak but real" pattern.

## 3. Post-hoc observations (not pre-specified; hypotheses only)

- The margin is positive on 87–100% of items in both arms. Under this
  length-normalised scoring the model prefers "Cannot be determined" almost
  everywhere, so the margin is a weak manipulation check here.
- With that caveat, qwen-1.8b's outputs give no sign that it distinguishes
  sufficient from insufficient premises in order3, syllogism or arith. A
  failed transfer on this model therefore cannot separate "the axis is not a
  sufficiency axis" from "this model does not track sufficiency in these
  families".
- Per layer, the shared axis separates lookup at AUC 1.00 (layer 14) and
  arith at 0.98 (layer 15), and reverses syllogism at 0.06 (layer 14). In
  lookup and arith the insufficient arm introduces a name that the context
  never mentions. A possible reading is that the mid-layer axis tracks an
  unresolved referent, not logical sufficiency. This needs its own
  pre-specified test before it is claimed.

## 4. Next

The same frozen rule runs on qwen-7b and yi-6b (writeup 26 §7, deviation 1).
