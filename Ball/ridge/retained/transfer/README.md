# The extra coordinate helped on one of three new shapes

[Protocol](protocol.md) · [Frozen shapes](shapes.md) · [Study](study.py) · [Cell results](cells.csv) · Paired differences (archived path `pairs.csv`) · [COBYQA comparison](coby_pairs.csv) · [Diagnostic](diagnosis.csv)

All main methods receive the supplied zero plus 64 calls in 128 dimensions. Use 16,384 common Haar orientations. Noise uses $c=.02$ with the two prescribed causal laws. The [mixed final site](../README.md) and the zero-fresh-displacement control get identical observations. The latter drops only the last signed component of the output.

## Primary findings

* Across endpoints A and B the larger of the two mean gaps fell from .253901 to .252730 with exact observations. The corresponding changes were .254028 to .252823 with the history law and .253985 to .252777 with the sign law. The comparator here is the [single length diagnostic](../../continuous.py).
* At $q=.5$ the retained rule lost to the fixed rule by .006063 on average with exact observations, losing 83.2% of pairs. Its maximum paired disadvantage was .09618. The mean disadvantage remained positive under both noise laws.
* On the new shapes only the oblique ramp improved on average from adding the fresh displacement. The sign of this comparison was the same under both error laws. The mixed rule beat both fixed controls on the tilted quadratic, lost to both on the elliptic profile, and lost to the fixed .8 length on the oblique ramp. The latter's difference from the optimized fixed rule was smaller than one standard error with exact readings.
* All six unprotected methods worsened every near-start case under each law, including exact observations. Both 64-call guards and the **65-call** check had zero regressions. The guards stayed at the origin on at least 99.59% of each near-start cell. This is protection with little progress near a minimizer.

### Paired cost of the fresh displacement

Each entry is the clean gap of the mixed rule minus that of the identical rule with the last displacement set to zero. Negative favors keeping it. The table uses original objective units. SE, frequency of loss, 95th percentile and maximum refer to exact readings.

| Case | Exact mean | SE | Loss rate | p95 | Maximum | History mean | Sign mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | −.001157 | .000020 | 39.5% | .000404 | .000679 | −.001152 | −.001155 |
| Half mixture | +.000492 | .000013 | 50.8% | .004603 | .011984 | +.000474 | +.000375 |
| B | −.001062 | .000033 | 54.8% | .002436 | .009979 | −.001052 | −.001095 |
| Tilted quadratic | +.004252 | .000063 | 70.4% | .017746 | .039345 | +.004293 | +.004316 |
| Elliptic | +.003670 | .000065 | 67.9% | .017343 | .047898 | +.003639 | +.003452 |
| Oblique ramp | −.000576 | .000028 | 42.4% | .004494 | .032360 | −.000599 | −.000681 |

### Exact main-instance means at equal budget

| Case | Fixed optimized | Fixed .8 | One length | Two values | Mixed | Drop fresh | Segment | Ball |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tilted | .309759 | .303983 | .288170 | .291678 | .292459 | .288207 | .288324 | .284942 |
| Elliptic | .278569 | .276244 | .278055 | .281508 | .281720 | .278050 | .284622 | .278210 |
| Oblique | .218435 | .216963 | .219188 | .221776 | .218485 | .219061 | .226903 | .219593 |

## Why the last coordinate failed

The [post-study diagnostic](diagnose.py) reuses the exact frames. Decompose $f(su+bv)-f(su)$ into $b\nabla f(su)^\top v$ plus the curvature remainder. Estimate that directional derivative by a central difference only for diagnosis. On the tilted quadratic the two terms averaged −.000103 and +.004356. On the elliptic profile they averaged −.000266 and +.003937. In both cases the extra step carried little directional information. Its magnitude incurred a much larger quadratic cost. The input to the lookup table ran below its minimum on 96.7% and 53.6% of those trials. Thus an unexpected background value caused a large displacement nearly independent of the correct sign. The oblique ramp hit that lower clamp in only .79% of trials, with terms −.001413 and +.000838. At the half mixture the linear term itself was positive.

## Safety and a general-purpose control

For the last queried x let $a$ be the nearest coefficient in the interval certified by $a(y+2\delta)-a(1-a)\|x\|^2/2\le0$ on $[0,1]$. Strong convexity guarantees $f(ax)-f(0)\le U(a)$ with this left side U. The segment rule returns $ax$. Since $f(0)-f_*\le2$, the gradient there has norm at most $\sqrt{8(2+U(a))}$. Thus moving toward the proposed output by at most $1-\sqrt{1+U(a)/2}$ still guarantees nonincrease by 4-smoothness. The ball rule uses this radius. These are mathematical protections on the full original class. A [separate exact-reading rule](../safe_lab/README.md) combines hard safety with a strict family advantage.

[COBYQA](coby.py) was restricted to 18 random coordinates and 64 paid calls after zero on the first 32 shared frames per cell. This allows it to build and update a local quadratic model inside the budget. It lost every paired comparison against the mixed rule on the three main new shapes. Its exact means there were .455516, .508565 and .487852. Near the optimum it improved all 96 exact starts, kept all 96 history starts, and worsened all 96 sign starts with largest increase below .000482. The dimension restriction matters for interpreting this control. The raw rows (archived path `coby.csv`) record 506 same-span fill probes following early exits, none of which changed the selected output.

## Integrity

The plan and methods (archived path `protocol.sha256`) were frozen before new shapes (archived path `shape.sha256`) were supplied. The seed and case loader (archived path `cases.sha256`) are recorded. A name collision in the first import prevented the first simulation from starting. The corrected study hash (archived path `study.sha256`) fixes import order and leaves the protocol unchanged. [Full-vector validation](dense.py) checked 891 transcripts, including budgets, output feasibility, final lengths and objective gaps. Run the study, COBYQA, dense validation, report and diagnostic scripts from this directory with Python, NumPy and SciPy. The local outcomes archive holds the per-draw clean gaps.

