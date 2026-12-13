# High-rank test at 64 calls

[Protocol](protocol.md) · [Blind tasks](blind.py) · Individual results (archived path `scores.csv`) · Paired errors (archived path `paired.csv`) · [Slopes and guaranteed gains](quality.csv) · [Movement check](diagnostics.csv) · [Implementation](run.py)

A paired pilot removes the quadratic contribution to every slope. On both fresh high-rank quadratics it beat the earlier .63 simplex under midpoint errors. At the same radius and pilot rank, the paired method also beat a simplex. Giving the simplex the full budget reversed both outcomes. **Recovering the additional 30 independent directions mattered more here than eliminating curvature contamination.** These are comparisons of protected procedures. The [worst-case separation](../window.md) concerns fixed designs and makes no claim of optimality among adaptive methods.

## Prospective checks

At 128 dimensions, 64 paid calls and starting gap .02592, there were 512 common draws per shape. Midpoint errors move reported values toward $1.25\|x\|^2$ by up to $.02/\sqrt{128}$. The first three tasks were explicit controls, followed by two unseen quadratic and two unseen nonlinear profiles. True mean gaps below are multiplied by 1,000.

| Method | Curvature 1 | Curvature 4 | Soft spike | Low terraces | High terraces | Soft bands | Smooth bend |
|---|---:|---:|---:|---:|---:|---:|---:|
| Window1 | 25.34 | 20.02 | 25.37 | 23.30 | 19.55 | 20.01 | 25.58 |
| Window34 | 25.34 | 20.02 | 25.37 | 23.33 | 19.56 | 20.01 | 23.44 |
| Same step, .34 simplex | 22.25 | 13.97 | 22.68 | 22.66 | 16.66 | 15.40 | 20.19 |
| Pair | 22.83 | 13.69 | 23.50 | 25.28 | 20.49 | 16.49 | 23.15 |
| Asym4 | 21.12 | 13.68 | 24.61 | 25.49 | 22.17 | 19.28 | 23.97 |
| Cal | 21.05 | 25.75 | 23.94 | 19.06 | 11.73 | 12.82 | 15.84 |
| Fixed35 | 20.52 | 23.04 | 22.34 | 19.99 | 12.18 | 13.32 | 16.74 |
| Rev | 21.12 | 22.87 | 22.86 | 19.86 | 11.96 | 12.82 | 16.55 |
| Four | 21.35 | 20.73 | 23.23 | 20.05 | 12.56 | 13.35 | 16.96 |
| COBYQA, rank 18 | 22.57 | 22.56 | 25.76 | 23.34 | 19.49 | 20.16 | 22.48 |

- Both unseen quadratic means for Window1 cleared .02548 even after adding three sample standard errors. Improvement frequencies were 99.61% and 100%, clearing the .68 test. The fixed soft spike was less favorable, with mean .025369 and movement 74.80%.
- Relative to Pair the mean reductions were .001980 and .000931 with paired standard errors .000043 and .000091. Relative to Asym4 they were .002189 and .002612. Both exact comparisons with Cal went the other way as forecast. Cal also beat Window1 on the two midpoint comparisons, by .004243 and .007826.
- For soft bands, which satisfies the local odd residual assumption, the .34 pilot gave midpoint mean .020012 and 95th percentile .022141. On smooth bend, which violates that assumption, shrinking the pilot from 1 to .34 lowered mean gap from .025580 to .023436, raising improvement frequency from 37.89% to 98.44%.
- With an exact first batch and errors opposing the final pair, the predicted movement probabilities on the soft spike were .2212, .7505, .9707 and .9985 at dimensions 64, 128, 192 and 256. Observations were .2031, .7480, .9922 and 1. The scalar curvature-1 control used the same projection. The threshold predicted every individual binary decision in all 18 diagnostic cells. This diagnostic uses the projection law and the actual simulated projection. It is separate from the four ordinary laws.

## Separating rank and step

Differences are Window34 minus comparator in millionths of gap. Negative favors Window34. Parentheses give the paired standard error. Both columns use midpoint errors.

| Comparator | Calls | Low terraces | High terraces |
|---|---:|---:|---:|
| .34 simplex at matched rank 31 | 34 | −1775 (24) | −1886 (24) |
| .34 simplex at full rank 61 | 64 | +670 (44) | +2893 (66) |
| Same sites with cap only | 64 | −81 (8) | −1809 (42) |
| Same sites with quarter step | 64 | −1081 (14) | −1660 (5) |
| Unverified pilot at rank 31 | 62 | +961 (9) | +1237 (4) |
| Fixed paired pilot at rank 32 | 64 | +1076 (12) | +1477 (15) |
| Verified extra pair at rank 32 | **66** | +145 (9) | +233 (14) |

The 34-call control uses 32 simplex vertices and two confirmation sites. Under alternating errors its shorter observation sequence can affect signs in general. Here the pilot lengths are even. On exact readings the formal cap-only control has zero step because its cap is proportional to the noise scale. Window uses the uncapped quarter-step fallback there.

## Adverse outcomes

On the two fresh quadratics under midpoint errors Window1's 95th-percentile gaps were .024873 and .021824, and maxima .025920 and .025034. On high terraces its mean advantage over Pair coexisted with losses on 30.86% of tapes, a 95th-percentile paired loss .002650 and a maximum loss .005613. That loss rate was 2.15% on low terraces.

Across three noisy laws at the main setting Window34 improved on 10,216 of 10,752 trials with no regressions. FixedPair improved on all 10,752, but had 161 regressions among 2,688 at .00648 and 386 of 2,688 at .00162. At the latter gap Window34 improved on only 98 draws and never regressed. Fixed35, Rev and Four regressed on 1,918, 1,920 and 1,909 respectively. Their worst increases were .019496, .018197 and .013554. Thus eliminating the late values helped the paired baseline in this panel at the larger gap but lost the protection needed nearer the minimum.

COBYQA used 42,792 paid calls, leaving 216 unused. The 128-dimensional version spent its budget initializing and returned the start. The 18-dimensional control regressed on 12 of 252 noisy trials. Both were paired on the first 12 verified frame digests per cell.

## Reproduction

[Protocol and seed](pre.sha256) · [Frame generator and COBYQA](panel.sha256) · [Held-out module](tasks.sha256) · [Run hash](run.sha256) · [Result hashes](results.sha256). Use the local Python with SciPy on the path. In a fresh copy omitting raw/, coby.csv and coby_trace.npz, run controls.py and run.py, then score.py. The raw files retain individual gaps, movement lengths, directional slopes, certificates, diagnostic outputs, law names and hashes of regenerable frames. The 503,328 outputs represent 34,164,264 logical paid calls. Shared orientations across methods and laws are paired observations. No draws were replaced.
