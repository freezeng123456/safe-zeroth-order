# Replaying the 128-dimensional losses

All 384 fixed versus recursive contrasts agree with the archived [transfer study](../transfer/README.md) to $10^{-12}$ in gap. This is retrospective. Each line averages the original 32 paired draws. Positive values hurt. $c=.02$ at the right. The first three terms are common to both error levels and use the exact derivative limit. Their sum is the center of the exact comparison up to the caps and finite radii.

| Shape | Blocks | Span | Step schedule | Moving sites | Exact total | Radius at .02 | Reports at .02 | Noisy total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cycle | 2 | .01064 | .00334 | .00629 | .02028 | .00002 | .00399 | .02428 |
| Cycle | 4 | .04489 | .00755 | .01205 | .06449 | .00001 | .00528 | .06978 |
| LogCosh | 2 | .00993 | .00837 | −.00874 | .00955 | .00011 | −.00035 | .00931 |
| LogCosh | 4 | .02194 | .01398 | −.01200 | .02391 | .00018 | −.00075 | .02335 |

## How the difference was separated

Start with the unprojected fixed proposal $-.3P\nabla f(0)$. Replace P by the sum of the recursive method's orthogonal centered projectors. In expectation this changes only rank, from 63 to 62 or 60. In this archived coupling the two spans are not nested. Next change the multipliers from 1.2 to the recursive schedule, then evaluate the gradients at the current iterate. Add the differential effect of the two methods' clipping rules (zero throughout this sample). Next replace gradients with exact values at the prescribed radii, then apply the original causal errors. Every row telescopes draw by draw. This ordering assigns interactions to the later factor.

An independent value-only comparison holds block layout, steps, clipping and radii fixed, then moves each block from the origin to the current point. At .02 the Cycle shifts cost .00888 ± .00086 and .01470 ± .00114 for two and four blocks. On LogCosh they saved .00906 ± .00065 and .01258 ± .00086. Uncertainty is one paired standard error. On Near the four-block errors cost .00227 versus .00249 in the fixed rule, overwhelming an initial gap near .0008. Lower regret relative to Fixed here still meant a worse result than staying put.

## What this changes

The sign of recentering depends on the objective, and the schedule almost exactly cancels the two-block gain on LogCosh. Reducing only the rank penalty need not help. The minimax comparison places a supremum over objectives on each side. It gives no sign prediction on one shared instance. The prospective tests use nested spans and two additional controls that hold the fixed step throughout.

[Replay](replay.py) · Draws (archived path `replay.csv`) · [Standard errors](replay.log)
