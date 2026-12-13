# When a safe feedback step stops paying

**The 62-call pilot.** The [protected ray](ray.md) needs two calls. A [nonlinear lower bound](ray_pilot/README.md) defeats the proposed sufficient alignment target for low-rank pilots. The [frozen stopping trial](stop/README.md) preserves the failed Wide prediction and losses to Cal.

**At 128 dimensions.** The [uniform 64-call theorem](window.md) covers all quadratic spectra and some nonlinear functions. The gap ceiling changes the answer. At .02592 the gain is measurable, at .00648 only [a microscopic uniform separation](all_quad.md) is proved. The [stationary fit](fit.md), [angular threshold](latitude.md) and [adaptive obstruction](span.md) explain limits. [Unknown narrow curvature](narrow.md) and [shifted pilot](shifted.md) give more specialized algorithms.

[First frozen trial](transfer/README.md) · [Unequal radii](asym_study/README.md) · [Valley prediction and proof](valley_test/README.md) · [Broad spectra](spectrum/README.md) · [192 to 256 dimensions](practical.md)

[Finite 64-call separation](band.md) · [Solver without gap input](solver.py) · [Gap-independent guarantee](unknown.md) · [Review and finite constants](unknown_audit.md) · [Checks](solver_check.md) · [Sharp thresholds](thresholds.md)

With errors of size $\delta=c/\sqrt d$, two scales control progress close to a minimizer. Suppose the starting gap $\Delta=f(0)-\min f$ lies in $[D,2D]$. Define
$$
 \epsilon=\delta/D,\qquad a=d\epsilon,\qquad t=d\epsilon^2=(c/D)^2 .
$$
The main result is a change in the **order of the exponent**. Feedback can give exponentially more expected progress than fixed sites over an intermediate range. Closer to the minimum, two fixed sites already attain the best possible leading exponent, even against full feedback.

## Precise game

The clean objective on $\mathbb R^d$ is 1-strongly convex with 4-Lipschitz gradient, with unconstrained minimizer in the unit ball. Fix it before private randomness. Give report zero at zero. Each error, including the first, has magnitude at most $\delta$ and later errors may depend on the current query and history. Pay $\lfloor d/2\rfloor$ further values in the ball. The ball-valued output must satisfy $f(X)\le f(0)$ on every admissible run, **including starts at the optimum**. Only scoring is restricted to $\Delta\in[D,2D]$, $0<D\le.1$. The solver may know $D$. Take the supremum over such algorithms of the infimum over the scored functions and allowed errors of
$$
 \mathbb E[(f(0)-f(X))/\Delta].
$$
Call this $G_B$ for a private fixed batch, $G_2$ for two batches and $G_A$ for fully sequential sites. Unused calls can be padded. Consider sequences with $\epsilon\to0$. The expressions below concern expected fractional progress. Absolute decrease has an additional scale $D$.

| Regime | Private fixed batch | Two batches | Fully adaptive |
|---|---|---|---|
| $t\to0$ | $\exp[-\Theta(a)]$ if $a\to\infty$ | $\Theta(1)$ | $\Theta(1)$ |
| $1\ll t\ll\log d$ | $\exp[-(3/2+o(1))a]$ | $\exp[-\Theta(t)]$ | $\exp[-\Theta(t)]$ |
| $t\gg\log d$ | $\exp[-(3/2+o(1))a]$ | $\exp[-(3/2+o(1))a]$ | $\exp[-(3/2+o(1))a]$ |

In original units the change is near gap scale $c/\sqrt{\log d}$, in the sense of the two separated regimes above. The table leaves the constant-factor window $t\asymp\log d$ unresolved. It gives no finite-128 crossover dimension. In particular the asymptotic rates must not be applied to $\epsilon\ge1$.

## Evidence for the bounds

- **Fixed batch.** The [fixed-site proof](fixed.md) gives the order for all $1\ll a\ll d$ and the coefficient $3/2$ above $\log d$. It uses the earlier [chord argument](../chords.md) with a new hard slope. The oppositely directed probes work without knowing $D$.
- **Small relative error.** Use $m=\lfloor(k-1)/2\rfloor$ pairs along Haar axes with radius $h=\sqrt{\delta\sqrt d}$, where $k=\lfloor d/2\rfloor$. If $\delta=0$ use $h=\sqrt D/d$. Let $Z$ estimate $-P\nabla f(0)$ by signed central differences in the measured plane. The odd remainder per derivative is $(3/2)h$-Lipschitz on the unit sphere after subtracting the linear and midpoint quadratic terms. Spherical Poincaré and the deterministic bound $\delta/h$ give $\mathbb E\|Z+P\nabla f(0)\|^2=O(h^2+d\delta^2/h^2)=o(D)$ uniformly. Project $Z/4$ to the ball. Completing the smoothness square about $-P\nabla f(0)/4$ and using nonexpansiveness shows expected decrease at least $(m/d)\|\nabla f(0)\|^2/8-o(D)$. The [final value check](../safe.md) costs at most $4\delta=o(D)$. The resulting guaranteed fraction is at least $1/16-o(1)$.
- **Intermediate.** [Screen the paired values](algorithm.md), combine directions whose differences exceed the tolerance, and check the resulting displacement once. The proof gives a worst-case guarantee of order at least $t^{-1/2}\exp(-72t)$. It uses the oddness and concentration of the nonlinear remainder, without assumptions of independent errors. A [localized hard family](information.md) proves $\exp[-\Omega(t)]$ even without safety, against full adaptation. The constants in these two bounds do not match.
- **Larger relative error.** The [sharp proof](upper_audit.md) and [independent audit](exponent_review.md) give the same $3/2$ for the best probability of strict improvement. The hard oracle only incorporates a new component of the hidden direction when omitting it would exceed its error allowance. After the final response it is possible to select a few more old sites to complete a stationary fit. Enumerating the possible lists avoids incorrectly assuming that the posterior after a missed detection stays uniform. The converse relies on reactive errors. The effects of fixed errors or milder safety requirements may differ.

## Even closer to the minimum

[Sharp detection thresholds](thresholds.md) cover the region where $\epsilon$ need not be small. One random reading guarantees some positive expected gain on all gaps above $23\delta/8$. Two suffice above $2\delta$. At $2\delta$ a stationary alternative can match the entire oracle, no matter how many calls are made. Near-optimal [held-out records at 128](../feedback_finite/price/line/near_fit/README.md) provide a finite illustration. All 2,560 noisy calibration stalls admit explicit stationary fits.

## Related work

[Information-theoretic lower bounds for erroneous convex oracles](https://proceedings.neurips.cc/paper/2015/hash/393c55aea738548df743a186d15f3bef-Abstract.html) and [Pasechnyuk-Vilensky, Pavlov, Takáč and Gasnikov](https://arxiv.org/abs/2306.16371) study limits on optimization under erroneous values. The latter treats a fixed deterministic perturbation and bounds the tolerable error for attaining a specified accuracy and success probability. Here the criterion is fractional progress at a prescribed initial gap, with a separate safety promise on all objectives and an oracle allowed to react. These distinctions matter to any comparison. No literature priority is asserted.
