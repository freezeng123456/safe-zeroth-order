# A half-dimension query budget

See the [main guide](../README.md) for the principal claims, limitations and reproduction commands.

## 1. Exactly what the algorithm knows

The [finite-budget model](feedback_finite/README.md) fixes an objective with curvature between 1 and 4 before drawing the private random seed. For dimension $d$ the supplied value at zero is zero, with absolute error at most $c/\\sqrt d$. The learner may pay for $\\lfloor d/2\\rfloor$ additional values, including repetitions. Errors can respond to the revealed sites and history. All queries, the minimizer and the output lie in the unit ball. Risk is the worst expected gap to the clean minimum. A safe algorithm additionally guarantees nonincrease on every run.

## Reading order

1. [Single-batch result](batch.md), [sequential bound](extrapolate.md), [finite separation](feedback_finite/four.md).
2. [Starting-gap analysis](stall/README.md), [stopping trial](stall/stop/README.md), [angle obstruction](stall/ray_pilot/README.md).
3. [Latest restricted-family evidence](stall/ray_pilot/inner/brief.md). The [earlier brief](BRIEF.md) predates the radius-.16 test.

These research notes preserve intermediate results. Some references to omitted raw data, historical variants and ancillary studies appear as plain text.
