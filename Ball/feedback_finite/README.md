# Feedback separates from a fixed batch at 1,536 dimensions

**Game.** The clean objective on $\mathbb R^d$ has 1-strong convexity and 4-Lipschitz gradient. Its unconstrained minimizer lies in the unit ball. Nature fixes it before private draws. Give the reading zero at zero, so $|f(0)|\le c/\sqrt d$. All further sites and the output lie in the unit ball. Pay exactly $\lfloor d/2\rfloor$ additional values. Errors bounded by $c/\sqrt d$ may react to the current site and the past. Within a batch sites are selected before its replies. Score the supremum of expected clean suboptimality over functions and errors. In particular the comparator may randomize the entire fixed design privately and use arbitrary postprocessing.

**Related 128-dimensional result.** Under full-class safety but scoring a narrower curvature band, [a simplex and an antipodal check](../stall/band.md) yield worst gap below .006038 against above .006453 for every private fixed batch at $c=.02$. [Transfer of a different one-reading rule](price/line/README.md) and [stationary witnesses](price/line/near_fit/README.md) motivated the design.

**At $d=1536$ and 768 paid values** the [truncated angular prior](truncated.md) gives a lower bound above 1.02991 for every fixed batch. [Four safe batches](four.md) achieve below 1.029794 through $c=10^{-12}$ and below 1.029864 through $c=10^{-9}$. Use [solve_four](four.py) for this dimension. [Arithmetic and trajectories](four.log).

**At 128 dimensions** the new [paired forecasts and tests](transfer/README.md) distinguish the price of a lost direction, changes in steps and moving the center. The norm-adaptive revision had one clean win against Full but lost to the longer fixed rule on all four boundary families. A [replay using the last block](../simplex/block.md) protected every noisy near start and sharply reduced the penalty on boundary starts.

**At $d=2048$ and 1,024 paid values** the following inequalities separate the two information models. Each row uses one fixed upper design valid from zero through the stated noise level. Bounds apply to the full class.

| Policy | Noise scale $c$ through | Worst expected gap | Descent every run |
|---|---:|---:|---|
| [Any private fixed batch](angular.md) | unrestricted | greater than 1.02912 | unrestricted comparator |
| [Five batches with shrinkage](safe.md) | $10^{-10}$ | less than 1.028880 | yes |
| [Five batches with shrinkage](safe.md) | $10^{-8}$ | less than 1.029093 | yes |
| [Five batches with tilted first frame](noise.md) | $1.12\cdot10^{-6}$ | less than 1.029040 | [final output guard available](reserve.md) |

For exact readings, the clean schedule from the shrinkage design in the limit of vanishing radii has upper bound 1.02885645. A positive radius is allowed. For example use the same safe prescription with design $c_*=10^{-12}$ and proof parameter $\gamma=.00005$ for a bound below 1.02886. Descent applies to accepted anchors and output. The function can increase at probe sites.

**At $d=4096$ and 2,048 values**, an independent [shifted hinge lower bound](shift.md) gives more than 1.02838 for every fixed batch. A [seven-batch rule](noise.md) achieves below 1.028374 throughout $0\le c\le5.9\cdot10^{-5}$.

Both tilted schedules admit an [optional safeguard](reserve.md) that preserves these rounded upper bounds. The guarded output cannot be worse than the start on any run. Intermediate anchors can be worse. In the [paired implementation checks](solver_check.log) the guard blocked a regression from an exact optimum but also rejected genuine improvements at two near-optimal starts. At 2,048 it returned the starting gap .00005847 in one case where the candidate achieved .00002691.

[NumPy implementation](solver.py) · [Tests](solver_check.py) · [Test log](solver_check.log). From this directory call \`solve_noise(read, d=2048, guard=True)\` or \`solve_safe(read)\`. Both expect a callback returning one reported value per site. The former also covers 4,096. The latter protects every accepted anchor and uses the lower noise limit. The supplied report at zero is already zero. Keep the seed private. The [guard checker](reserve.py) verifies the two thresholds in exact arithmetic.

A simpler [two-batch design](pilot_gain.md) uses the length of the pilot gradient to revise its first displacement when forming the final answer. At dimensions divisible by four from 128 its clean guarantee is $1.02981+2/d$. This improves the limiting two-batch bound and crosses the fixed upper 1.04 at 200. This last comparison is between upper bounds only.

## What changed

- [Angular concealment](angular.md) limits the usefulness of both long and short fixed probes. It charges information from the pattern of hits as well as exact data on hits. The lower proof tolerates some exposures instead of discarding all draws with a hit.
- [Clipping](cap.md) is charged only when radial projection would increase the distance to the vector in the interpolation inequality. The sum of those expected penalties is below $8\cdot10^{-13}$ already at $d\ge128$ for the stated schedules. This does not assert that clipping is rare on every objective.
- [Noise](noise.md) is charged in the same inequality at the actual measured point. The first block uses all its directions. Later blocks pay one direction apiece for centering. [Shrinkage](safe.md) shortens each measured step by its pathwise error radius to make every accepted anchor safe.

These are sufficient dimensions and error levels. The [previous 262,144-dimensional proof](../finite.md) remains intact. There is no claim of a minimum dimension or a pointwise win on typical objectives. The [128-dimensional losses](../crossover/diagnosis.md) and [held-out tests](../crossover/README.md) concern different, pointwise comparisons.

## Checks

The arithmetic checks run with standard Python and assertions enabled. Use [angular.py](angular.py), [shift.py](shift.py), [cap_check.py](cap_check.py), [safe.py](safe.py) and [noise.py](noise.py). The smallest numerical margins are in the comparison at 4,096. The guarantees use exact real arithmetic and the stated ideal distributions. Publication priority has not been established.

The related work includes [Diakonikolas and Guzmán on parallel local oracles](https://jmlr.org/papers/v21/19-771.html) and [Loginov and coauthors on call and round complexity under higher smoothness and multiple noise components](https://arxiv.org/abs/2610.05517). Here the comparison fixes a total budget below dimension, uses bounded errors alone and separates worst expected objective gaps at explicit dimensions.
