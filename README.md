# Safe zeroth-order optimization

Internal AI-assisted research draft. The proofs, numerical certificates and synthetic trials have not received external peer review.

The learner gets a reading at zero and half as many additional function values as dimensions. The objective is 1-strongly convex with a 4-Lipschitz gradient. The minimizer, queries and output lie in the unit ball. A bounded error of size at most $c/\sqrt d$ may respond to each new query and earlier observations. Safety requires the returned point to be no worse than the start on every run.

## What the evidence supports

* **Full class.** At 1,536 dimensions, 768 paid values and $c\le 10^{-9}$, the [four-batch argument](Ball/feedback_finite/four.md) bounds worst expected suboptimality below 1.029864. The [fixed-batch lower bound](Ball/feedback_finite/truncated.md) exceeds 1.02991 even for private random designs. The separation is small and uses nearly exact data. See the [asymptotic analysis](Ball/extrapolate.md) and [fixed-batch limit](Ball/batch.md).
* **128 dimensions.** With 64 calls, $c=.02$ and starting gap at most .02592, [Sec31](Ball/stall/tilt/README.md) reduces the worst-case gap ceiling by at least 2.8978% on quadratics. [Safe fixed designs](Ball/stall/window.md) guarantee less than .391%. Safety covers the full class. The comparison of expected gaps uses a restricted class. The full-class comparison under these conditions remains open.
* **Transfer.** Early stopping lowered mean loss in all 36 main comparisons with continued pairing, but in only 7 of 36 against the calibrated policy. The [trial report](Ball/stall/stop/README.md) includes a missed prediction and [paired scores](Ball/stall/stop/paired.csv). The [failure of an alignment criterion](Ball/stall/ray_pilot/README.md) motivated a [direct improvement bound on two cone families](Ball/stall/ray_pilot/inner/gain.md).

## Reproduce

Use CPython 3.12, NumPy 2.3.5 and SciPy. From the repository root, run the arithmetic certificates, full-size trajectories and the 40,000-draw simplex check.

```sh
python3 -B Ball/feedback_finite/four.py --trajectories
python3 -B Ball/stall/window_check.py
python3 -B Ball/stall/tilt/same_step.py
python3 -B Ball/stall/stop/check.py
python3 -B Ball/stall/ray_pilot/inner/gain_check.py
python3 -B Ball/stall/ray_pilot/inner/verify.py
```

To regenerate the paired trial in a working copy, enter `Ball/stall/stop`, run `python3 -B trial.py` once, then `python3 -B score.py`. This creates raw arrays and replaces aggregate tables. The snapshot keeps selected tables, code and technical notes. Large arrays and machine-specific logs are omitted. Historical hashes may also refer to omitted files. The scripts check calculations and implementation behavior. The mathematical arguments still require review.
