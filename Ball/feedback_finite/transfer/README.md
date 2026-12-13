# What the revised pilot predicted at 64 calls

The [frozen predictions](shapes.csv) passed the exact-reading sign test on **53 of 53 eligible contrasts** over four independent shapes and seven dimensions. The rule correctly anticipated where feedback hurts. In dimension 128 the revised pilot beat the full rank 1.2 step, a rank-matched control, and a control with the same step schedule and no shift on **one** of the four boundary families. The full rank 1.4 step did better on **all four** with exact values. This weakens the practical case for this version even on the family where recentering helped.

## Frozen test

The [plan](protocol.md), [scalar predictions](scalar.csv) and [forecast code](predict.py) were [hashed](forecast.sha256) before the [new shapes](withheld.py). After shape design, [shape predictions](shapes.csv) were computed and [hashed along with the evaluation](evaluation.sha256) before scoring. The 75% sign criterion concerned exact predictions of magnitude above .001 against Full and Frozen. These gave 25/25 and 28/28 respectively. The additional shift prediction was correct in 21/21 eligible cells. The 53 contrasts are related across dimensions and comparators. The result is a check on this model across these shapes, with no binomial population inference. The scalar formulas cover ideal unprojected steps.

All main rules pay $d/2$ values. Take a fixed objective, a common private random frame, and score the final clean gap. The quadratic forms have 4 and 3 distinguished axes, with bulk curvatures 3.85 and 1.15. Nonlinearities use two rotated pairs of squared hinges and an off-center elliptic pseudo-Huber penalty. See [shape implementation and checks](withheld.py). The geometry is held fixed across random tapes. The first 12 tapes at 128 also serve for external controls. Every cell uses 1,024 draws at 128 and 512 at other dimensions for boundary minimizers, 256 at 128 for near minimizers.

## What changed at 128 with exact boundary data

Positive differences are losses. The first three columns telescope to Rev minus Full. Match drops one independent direction by centering the second block. Still changes only the output coefficients. Rev takes its second block at $1.141Y$ instead of zero. Frozen retains that anchor and the fresh step but replaces the revised pilot coefficient by 1.2. All numbers are paired mean changes in gap units.

| Shape | Match − Full | Still − Match | Rev − Still | Rev − Full (SE) | Rev − Frozen |
|---|---:|---:|---:|---:|---:|
| Soft axis | .002616 | −.000532 | −.003544 | −.001460 (.000142) | −.001713 |
| Stiff axis | .014571 | .031400 | .061198 | .107168 (.000928) | .025420 |
| Hinge frames | .015743 | .016300 | .003702 | .035745 (.000787) | .006821 |
| Elliptic | .003585 | −.000791 | −.000691 | .002102 (.000160) | −.001820 |

| Shape | Full 1.2 | Full 1.4 | Rev | Four | Rev loss rate vs Full | 95th percentile | Maximum loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Soft axis | .44085 | .43744 | .43939 | .44575 | 27.4% | .00700 | .03642 |
| Stiff axis | .53691 | .47668 | .64408 | .68945 | 100% | .15989 | .25990 |
| Hinge frames | .72055 | .65276 | .75630 | .80009 | 98.8% | .08370 | .16165 |
| Elliptic | .41917 | .41466 | .42127 | .43053 | 58.0% | .01279 | .04425 |

The negative picture on the stiff family has a structural explanation. For a single distinguished axis of curvature $\lambda$ and bulk $\beta$, a pilot capturing fraction $s$ of the squared axis length leaves the fresh negative gradient scaled by $1-1.141(\lambda-\beta)s/4$. A stiff axis therefore attenuates the fresh step on this class, even if the optimum in the sampled span calls for a long step. On the soft axis the sign reverses. Each additional lost direction costs order $1/d$. The changes in step length and fresh gradient can persist. The [forecast](predict.py) applies the multiaxis version by inserting mean projections in the objective and gradient.

At the tested dimensions $64,128,192,200,256,512,1024$ the first negative mean versus Full was at **128** for the soft quadratic and **512** for the elliptic penalty. No such crossing occurred for the stiff quadratic or hinge frames, still worse by .09507 and .02119 at 1,024. The upper-bound comparison at 200 in [the proof](../pilot_gain.md) has a different interpretation.

## Noise and safety

At $c=.02$ the alternating-error Rev minus Full means at 128 were **+.000928, +.107933, +.036025, +.002689** in table order. First negative sample means moved to 256 and 1,024 on the soft and elliptic families. Some differences close to these crossings are small compared with their standard errors. Against Frozen the soft-axis revision lost at every tested dimension. The additional reactive law at 128 gave **−.002485, +.088971, +.016689, −.002203** against Full. These two error laws are examples, not a search over the worst oracle.

No boundary method regressed from the start at 128. At minimizer radius .02 the exact runs also had no regressions. Under alternating noise Full, Rev and Four each regressed **1,024/1,024** times. Rev's worst increase was .014446. Under the reactive law they regressed **579, 768 and 703** times. Both protected variants and the orthogonal-pilot protection stayed at zero in all 2,048 noisy near-start cases. They gave up genuine gains, for example on the reactive hinge family.

The protected rule accepted all exact candidates. On 4,096 noisy boundary cases per law it accepted 1,972 alternating and 1,868 reactive candidates. The first-block [simplex fallback](../../simplex/step.md) made a nonzero certified move on **every** other boundary case at 128. It still discarded much of the measured gain. For the soft quadratic under alternating errors the respective gaps at the start, after fallback, and for Rev were .57857, .54510 and .45279. This motivates using the second block in the certificate.

## Equal-call external reference and checks

The [COBYQA controls](coby.py) used supplied zero plus exactly 64 calls each, 576 runs altogether. On the common first 12 draws per cell, Rev beat both the 18-coordinate and ambient variants in mean on every boundary cell. Guard lost to the reduced solver on two reactive cells by .00265 and .00114. The reduced solver regressed on 48/48 alternating near starts and retained the origin on all reactive near starts. The ambient solver exhausted the budget in initialization on its 64 positive coordinate probes. Its status code 6 during initialization is not evidence that it used extra calls. This is a severe budget limit on quadratic model construction. Traces (archived path `coby_trace.npz`) and paired data (archived path `d128_pairs.csv`) record the actual comparisons.

[Dense replay](dense.md) checked 2,976 method runs and their 190,464 paid calls. The fallback code permits radius 1 although the protocol specified .99. No archived output exceeded .99. On a constructed stress case outside the evaluation it can exceed .99. For future use cap it by convex interpolation with zero. The final three fields of cells.csv (archived path `cells.csv`) are diagnostics of the shared tilted Guard and its pilot in each cell, repeated across methods. Use [dense.log](dense.log) for the orthogonal pilot. All gap and paired fields are method-specific. The tested first frames are analytically nonobtuse. For arbitrary frames see the [geometry caveat](../../simplex/step_audit.md).

[Scoring script](score.py) reads raw arrays (archived path `raw`) and generates detailed comparisons (archived path `d128_pairs.csv`) and [forecast scores](forecast_score.csv). All dimensions against Full (archived path `cells.csv`) · [Matched controls](pairs.csv) · [Simulation](eval_rules.py) · [External runs](coby.csv) · [Pre-run solver hash](coby_pre.sha256). Preserve the original seed and hashes. Regenerate in a copy without the raw caches to reproduce the full simulation.
