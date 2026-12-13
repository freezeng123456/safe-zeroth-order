# When to stop buying paired slopes

The first several pairs measure the slope norm in a random subspace. Once that norm is high enough, a solver can spend the remaining budget on a much larger subspace, then measure its proposed direction once in both signs. This **remeasurement** gives a bound even if the new proposal is arbitrarily bad. No test of whether the curvature was accurately estimated is needed.

At $d=128$, 64 paid values, $c=.02$ and gap ceiling $D=.02592$, the following are lower bounds on $(D-W)/D$, where $W$ is worst expected clean gap. They hold for **any choice of the checkpoints**, and include completing all 31 pairs. The fixed bound is [below .391%](../window.md#a-stationary-function-matching-most-directions) in every row. On quadratics the [improved fixed-count step](../tilt/README.md) already gives over 2.89%. The case for switching is empirical recovery of rank when the data support it.

| Paired radius $R$ | Odd residual parameter $L$ | Guaranteed saving |
|---:|---:|---:|
| 1 | 0 | > 2.79% |
| .34 | 0 | > 2.25% |
| .34 | .25 | > .90% |
| .28 | .25 | > 1.02% |
| .22 | .5 | > .425% |

[Implementation](renew.py) · [Exact checks](check.py) · [Log](check.log) · [Test protocol](protocol.md) · [Cumulative stopping forecast](forecast.csv).

## Assumptions

Use the [same information and protection requirements](../window.md#game). The objective is fixed before private randomness. Each bounded error can use the current query and the history. The score is over all initial gaps $\Delta\le D$ and all errors. Write $g=-\nabla f(0)$, $\delta=.02/\sqrt{128}$ and $h=\sqrt{8\delta/3}$. For scoring it suffices that every unit vector $w$ obey
$$
 \left|\frac{f(-rw)-f(rw)}{2r}-g^\top w\right|\le Lr^2/6
 \quad \text{at }r=R,h .
$$
This **two-radius value condition** is implied by the [local gradient condition](../practical.md#game-and-results). It allows arbitrary even components compatible with global curvature. The value condition need not hold at the sites used to propose additional directions. At $L=0$ all quadratics qualify. Safety requires only global 1-strong convexity and 4-smoothness, with the minimizer, query sites and output in the unit ball.

## A certificate for changing the measurement plan

Define
$$
 E=\delta/R+LR^2/6,\quad B=2\delta/h+3h/4+Lh^2/6,\quad
 b=3h/4-Lh^2/6 .
$$
Draw an orthogonal frame privately. Its first 31 axes are a potential sequence of paired readings. After $j$ pairs at $\pm Rw_i$ put
$$
 Z_j=\sum_{i=1}^j\frac{y(-Rw_i)-y(Rw_i)}{2R}w_i .
$$
Check at $j=5,9,13,17,21,25$. On the first success
$$
 \|Z_j\|\ge1.16B+\sqrt{j+1}\,E ,
$$
change plans. Use $s=60-2j$ values for a centered regular simplex of radius .18 on $s-1$ fresh axes orthogonal to the first $j$. Take its normalized negative linear interpolation slope as $u$, with a unit fallback in that span. Spend two values measuring $u$ at $\pm R u$ and add that scalar slope times $u$ to $Z_j$. This produces $Z$. Any unit proposal orthogonal to the first $j$ gives the same theorem. We have paid 62 calls and used $j+s-1=59-j$ independent axes. If no test succeeds finish all 31 pairs and use $Z=Z_{31}$.

Take $v=Z/\|Z\|$ with any unit fallback in the measured span. Let $q=g^\top v$. On early stopping, the projected gradient on the first $j$ axes plus $u$ is within $\sqrt{j+1}E$ of $Z$, since the scalar errors are bounded even for the data-dependent axis $u$. As $\|Z\|\ge\|Z_j\|$, this gives $q\ge1.16B$. No probability statement conditional on a stopping decision was used.

## Two final calls

Read $y_\pm$ at $\pm hv$. Compute
$$
 d_s=\frac{y_- -y_+}{2h},\quad m=(d_s-\delta/h-3h/4)_+,
 \quad \widehat K=\operatorname{clip}_{[1,4]}((y_-+y_+)/h^2).
$$
For $m\le b$ take $t=\min(m,(m+b)/4)$. For $m>b$ clip $d_s/\widehat K$ to $[(m+b)/4,m/2]$. Limit the result to one and return $tv$. The estimate $\widehat K$ uses the supplied zero and can be biased even on quadratics. It is used only inside this interval.

**Safety.** If $m>0$ then $q\ge m$ by Taylor bounds. For $m>b$ the step is at most $m/2$, sufficient by smoothness. The smaller-margin branch uses an additional inequality. Put $F(x)=f(xv)-f(0)$ and write $F''(x)=1+U(x)$ almost everywhere, with $0\le U\le3$. From the two observations, using the largest possible curvature on the negative side,
$$
 q\ge m+\frac1{2h}\int_0^h(h-s)U(s)\,ds.
$$
For $0\le t\le h$ the coefficient of $U(s)$ in the resulting upper bound for $F(t)$ is $(t-s)_+-t(h-s)/(2h)$. It is positive only up to $th/(2h-t)$. Integration gives
$$
 F(t)\le-mt+t^2\left(\frac12+\frac{3h}{4(2h-t)}\right).
$$
Here $t\le b/2\le3h/8$ and $t\le m$, so the coefficient is at most $25/26$. This is the [secant improvement](../tilt/README.md). A zero margin gives a zero step.

## The saturation level

On the scored class $b\ge.49B$, and for $m>0$,
$$
 q-B\le m\le q-b .
$$
Since $\|g\|\le\sqrt{8D}<1$ the output cap cannot bind. Set $a=\min\{.16B,(q-B)_+\}$. We claim the decrease is at least $a(B-a)$. For $q\le B$ this follows from safety. Otherwise:

- For $m\le b$, one has $m\ge a$ and $b/3\ge.16B$, so $a\le t\le q/4$. Smoothness gives $t(q-2t)\ge a(q-2a)\ge a(B-a)$.
- For $m>b$, $b/2\le t\le(q-b)/2$. The minimum of the same concave quadratic on this interval is $b(q-b)/2$. This is at least $.49B(B+a-.49B)/2\ge a(B-a)$ for $0\le a/B\le.16$.

The bound is constant once $q\ge1.16B$. This explains the stopping criterion.

## Why the original probability law still applies

Let $P$ project onto the entire 31-axis paired prefix of the initial random frame, even when unused. For $p=\|Pg\|^2/\|g\|^2$ use the unconditional $\operatorname{Beta}(15.5,48.5)$ law, choosing any fixed direction at zero gradient. Define
$$
 A(x)=\min\{.16B,(\sqrt{(x-31E^2)_+}-B)_+\},\qquad
 H(x)=A(x)(B-A(x)).
$$
On a run completing the 31 pairs, distance from $Pg$ to the ray through $Z$ gives $q_+^2\ge 2\Delta p-31E^2$. Thus the decrease is at least $H(2\Delta p)$. On a stopped run the decrease is at least the maximum of $H$, so the same inequality holds for the same original $p$, regardless of the decision. This coupling uses no simulated future oracle replies.

The derivative of $H$ where it increases is at most $1/2$. Hence $\Delta-H(2\Delta p)$ is nondecreasing, giving
$$
 W\le D-\mathbb E H(2Dp).
$$
The [rational lower sum](check.py) uses 10,000 beta-density intervals, outward square-root bounds and rational endpoint arithmetic. The proof concerns exact operations and ideal Haar axes. The software uses double precision and guards tiny differences.

## New rotations and two preregistered spectra

[Protocol](protocol.md) · [Forecast](forecast.csv) · [Observed decisions](checkpoints.csv) · [Ranks](stops.csv) · [All gaps](scores.csv) · [Paired statistics](paired.csv) · [Independent solver checks](audit.log).

At d128 and gap .02592, Renew1 improved the mean on all 36 shape–law cells relative to completing 31 pairs with the **same final step**. The comparison removes the effect of the new length formula. Against Cal it won zero of nine exact means, one midpoint, one alternating and five adverse. Against the .34 simplex the corresponding counts were eight, three, four and three. The rank decision is helpful within the paired design. The test provides no overall superiority across all solvers.

For the two new spectra, half the eigenvalues have each of the displayed values. The negative gradient has exactly half its squared norm in each eigenspace. Rotating within the larger-eigenvalue space to combine equal gradient coordinates into one feature in [the generator](forecast.py) has no effect on the full Haar orientation law.

| Spectrum | Predicted mean rank interval, center | Observed rank | Stop fraction | Mean gap reduction vs continuing | Paired SE | Loss probability |
|---|---:|---:|---:|---:|---:|---:|
| Wide, 1 and 4 | 32.35–36.38, 33.67 | 33.26 | .379 | .000080 | .000014 | .152 |
| Medium, 2.3 and 3.7 | 40.75–44.20, 42.33 | 42.70 | .984 | .002086 | .000056 | .012 |

These 512-draw midpoint comparisons confirm the direction of both mean predictions. The predicted advantage over the soft spike also held, with just .000004 mean reduction there. The 95th percentile and maximum of Renew1 minus continuing were .000215 and .000744 on Wide and −.000148 and .000189 on Medium. Cal beat Renew1 on both new shapes by .002932 and .002651. On Wide Renew1 beat Simplex34 by .001322, while on Medium it lost by .000830.

**One forecast failed.** We predicted at least eight extra axes on both spectra, relative to 31. Wide gained only 2.26. This failure was already implied by the separately frozen analytic forecast and should have been caught before evaluation. Summing the six cumulative switching probabilities against rank increments $4,4,4,4,4,3$ gives the mean rank in excess of 31. Even the upper bracket on Wide only permits 5.38 extra axes. The effective curvature $\|g\|^2/(2\Delta)$ is the harmonic mean, 1.6 on Wide and about 2.84 on Medium. Thus dispersion can reduce the signal that pays for new directions. Both spectra had zero early decisions at the smallest gap as predicted.

Across 186 cumulative checkpoint predictions, none fell outside the population bracket expanded by three endpoint binomial standard errors. The maximum absolute error of the central approximation on main-setting midpoint cells was .0662 after rounding upward. This is a check of the geometry, not a simultaneous confidence interval.

**What remeasurement bought.** Compared with using the raw new simplex slope on the same branch, remeasuring the aggregate direction helped by .000013 and .000009 in the two new midpoint means. On smooth bend the advantage was .001984 (SE .000029), and the early method beat continuing by .005953 (SE .000071). Smooth bend lies outside the conditional theory. Omitting the two reserved calls altogether gave the same outputs as discarding their values on these laws, as verified for every draw.

**Near a minimum.** At the main setting the three noisy laws gave 13,266 improvements in 13,824 runs for Renew1, with no regressions. The unguarded FixedPair improved on all these draws. At gap .00648 it regressed on 146 of 3,456, rising to 386 at .00162. Fixed35 regressed on 2,433 at the latter gap, with worst increase .019576. Renew1 then improved on only 292, stayed put on the rest and never regressed.

The [direct audit](audit.py) ran 3,050 solves independently of the vectorized study. All 195,200 paid sites passed ball and budget checks, all observed ranks matched, and every reported lower bound held. It included 300 stationary starts. The [frozen trial](trial.py) used 594,432 logical outputs and 39,550,276 logical calls. Its archived individual arrays, shared generator seed, orientation hashes and cost vectors allow replay in a copy without raw/ by running trial.py then score.py. [Precommitment](pre.sha256) · [Forecast hash](forecast.sha256) · [Trial hash](run.sha256).
