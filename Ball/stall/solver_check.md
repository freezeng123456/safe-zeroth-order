# Paid calls and safety in the gap-independent solver

[Checks](solver_check.py) · [Both runs](solver_check.log) · [Algorithm](unknown.md)

The [current solver](solver.py) used exactly $\lfloor d/2\rfloor$ paid calls on all 558 traces at dimensions 12, 13, 64, 128, 129 and 256. No clean objective increased. Maximum site and output norms were both 1. The largest excess of a reported certificate over the calculated decrease was $4.45\times 10^{-16}$ rounded up. The checks used absolute tolerance $3\times10^{-13}$ and separately counted every positive clean increase, however small.

**Budget and adaptation.** Count actual calls after the free origin report. At 128 the noisy branch takes 61 pilot values, two probes in opposite directions and one final value. Exact data transfer those two readings to the pilot. The first 63 sites agreed across objectives with the same seed and noise setting. Across dimensions, 355 of the 558 stress cases had a zero proposal. The solver still paid for a final site of norm .5 and ignored its report. No comparison depends on extra calls.

**Coverage.** The 27,900 paid readings included exact data, errors reacting to the point or the history, and a negative error at every reading. Tests covered diagonal quadratics, a quadratic plus squared positive parts, 144 stationary and 144 radius-.02 starts, and aligned controls for both directions, both radius caps and the truncated geometric tail. Aligned tests prescribe an orthogonal frame for branch coverage. Their frequencies have no performance interpretation.

The scalar checks compare 20 interval fixtures and 288 quadratic cases against the two secant bounds, plus 720 paired cases with reflected and asymmetric curvature. One synthetic interval input deliberately exceeds the model to test the unit cap. Eight spacing tests include clipped pair radii.

## Why the numerical checks matter

The [earlier version](before_rounding.py) passed the absolute tolerance yet regressed on eight stationary cases. Three additional dimension-128 controls isolate the cause.

| Stationary objective or setup | Earlier clean increase | Current clean increase |
|---|---:|---:|
| Exact half squared norm, seed 17 | 2.58e−76 | 0 |
| Noisy diagonal quadratic with trial radius about 1e−10 | 3.13e−21 | 0 |
| Noisy opposite probes at an asymmetric curvature change | 2.81e−36 | 0 |

The first case converts tiny differences in nominally equal pilot lengths into a trial. In the second, the trial change disappears when added to the initial offset and reporting error. In the third, the pair bound subtracts quantities that agree in real arithmetic. The revised code discards negligible exact pilot variation and checks each certificate against the magnitudes used to compute it. It stayed at zero on all 50 exact sphere seeds and both noisy controls. These are finite numerical checks. The pathwise theorem assumes real arithmetic, and the floating guards can reject genuinely tiny improvements.
