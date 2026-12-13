# A single calibrated step at 64 calls

The [calibrated rule](rule.md) used one value after measuring 63 directions. On five fresh boundary shapes at dimension 128, with exact readings, it beat the earlier two-value correction and both recursive schemes in every mean comparison. It beat the .35 fixed step on three, and the best of four fixed baselines selected separately per shape on **one**. With noisy near starts, it avoided every regression but stayed at zero. These results concern the [frozen panel](protocol.md), with no distribution-free performance claim.

[Solver](calibrate.py) · [Safe radius](line_audit.md) · [Exact slope theorem](condition.md) · [Independent replay](replay.md)

**Could postprocessing have prevented the 2,560 stalls?** [Every noisy near-start transcript admits a stationary quadratic](near_fit/README.md), verified with exact integer calculations on the archived inputs. Under full-class safety, moving requires different information. The [next algorithm](../../../stall/band.md) uses two opposite values after its pilot.

## Rank versus step at 128

A positive paired difference is a loss. Cal uses 64 reports. Match uses .35 on the same 63-direction pilot. Fixed35 adds the missing direction. Ray spends two calls on a scalar correction after its own centered pilot and has effective rank 61. Plus uses 64 pilot directions and **one extra call**, for 65 reports in total. The last column compares Cal with the best fixed rule in sample by that shape's mean. Each row uses 1,024 common frames.

| Shape | Cal gap | Cal − Match | Cal − Fixed35 (SE) | Cal − Ray | Cal − Plus | Best fixed | Cal − best |
|---|---:|---:|---:|---:|---:|---|---:|
| Split | .53330 | −.02321 | −.01879 (.00025) | −.00932 | .00459 | .30 | .00120 |
| Ladder | .33895 | −.06521 | −.06101 (.00050) | −.01944 | .00372 | normalized | .00141 |
| Ramp | .44013 | −.24949 | −.23575 (.00102) | −.02695 | .01024 | .40 | −.14540 |
| Crossed | .88690 | −.00063 | .01057 (.00050) | −.02182 | .01125 | .35 | .01057 |
| Shells | .59628 | −.00685 | .00246 (.00039) | −.01827 | .00915 | .40 | .00875 |

On Crossed and Shells the matched-rank savings were smaller than the cost of the direction. On Ramp the extra call changed the step enough to pay for the direction by a wide margin. Ramp's curvature grows from 1 to 4. This gain is relative to the specified choices. The table does not show that calibration beats an oracle with a continuously tuned length or all fixed designs. On exact readings the scalar safety cap never bound at 128.

| Cal vs Fixed35 | Fraction worse | 95th percentile of paired loss | Worst paired loss |
|---|---:|---:|---:|
| Split | 2.44% | −.00446 | .02527 |
| Ladder | .10% | −.03496 | .01141 |
| Ramp | 0% | −.17932 | −.11475 |
| Crossed | 85.94% | .04250 | .14638 |
| Shells | 41.70% | .02676 | .08978 |

**Mean performance and worst shape disagree.** The equal-weight average of the five exact means was .55911 for Cal, .57827 for Ray, .60519 for Fixed40 and .61962 for Fixed35. The largest shape mean was .88690 for Cal versus .87633 for Fixed35. The largest mean across five functions is only an empirical stress statistic.

## Forecast and noise

The [forecast](predict.py) inserts the exact mean and variance of the projected squared length into a two-point rule. Conditional on that length the transverse orientation is integrated with symmetric moment-matched directions in the active subspace. This uses clean shape formulas before observing random tapes. The [predictions](predictions.csv) passed the 80% sign criterion on **50/50 eligible exact contrasts**, equally split between Fixed35 and Ray, and 21/21 supplementary Match contrasts. The comparisons share shapes across dimensions and use common frames. They are not independent trials. At 64, 128, 256, 512 and 1,024 the Shells mean first beat Fixed35 at 256. Crossed stayed worse through 1,024, with the disadvantage down to .00141.

At $c=.02$ the clean predictions against Fixed35 still got 25/25 alternating means correct. Against Ray they got only 17/25. At 1,024 Cal lost to Ray on Split, Ramp and Crossed by .00758, .00757 and .01228. Ray uses a different noise radius and its pilot centers every value. At 128 Cal beat Ray in all alternating cells and four of the five reactive cells. The reactive Split loss was .00244. Cal beat the earlier two- and four-batch means in all 15 boundary cells at 128. Neither noise law is claimed to maximize risk.

Near starts have minimizer radius .02. The unprotected Cal proposal regressed in **all 2,560 noisy cases**, with worst increases .00962 under alternating and .00681 under the reactive law. Cal and Ray had zero regressions. Cal stayed at zero every time. The exact Cal runs improved every near start. [Cap and zero counts](diagnosis.csv) · [All means and regressions](cells.csv) · [Paired tails](pairs.csv) · [Forecast score](forecast_score.csv).

## Controls and reproduction

[New shape implementations](withheld_line.py) cover two quadratic spectra, a ramp in curvature, six interacting smooth ridges, and a radial oscillation. Each objective is fixed before the private rotation. Use [design hash](design.sha256), [panel and prediction hash](panel.sha256) and [seed hash](seed.sha256) to check the sequence. [Simulator](eval_line.py) · Raw paired arrays (archived path `raw`) · [COBYQA runs](coby.csv) · Solver traces (archived path `coby_trace.npz`).

The [COBYQA controls](coby_line.py) ran on the first 12 paired orientations at 128. Cal won all 15 boundary means against each external control on that subset. The ambient solver exhausted its allowance during initialization. The 18-dimensional one completed early on 13 exact Ramp starts. The full comparison used 45,992 paid calls in 720 runs with 88 unused. The [initial scorer](score_line.py) assumed all allowances had been spent and stopped at its assertion. The [corrected scorer](score_actual.py) records actual calls, including Match's 63, and retains early exits. The frozen algorithm, forecasts, raw runs and original scorer are unchanged. The [independent dense check](replay.md) verified 5,460 algorithm runs and all 720 external traces. To rescore use **python3 score_actual.py** from this folder with NumPy and SciPy available.
