# A safe feedback advantage at 128 dimensions and 64 calls

A randomized simplex identifies a direction. Two short probes along that direction determine whether the optimizer can safely move. Both short probes are chosen at once.

| Policy | Worst expected clean gap |
|---|---:|
| Every private fixed batch satisfying the safety requirement | **greater than .006453** |
| [62 pilot values and two responsive values](band.py) | **less than .006038** |

The absolute separation exceeds .000415. The adaptive rule cuts at least 6.82% from the starting-gap ceiling in worst expected gap. For a fixed design a specific scored objective and error field restrict the probability of any movement to less than .413%. The bounds allow arbitrary nonlinear decoding. [Rational checks](band_check.py) · [Log](band_check.log) · [Fixed-design audit](finite_audit.md) · [Pilot audit](band_audit.md).

## Scope

Use $d=128$ and $\delta=.02/\sqrt{128}$, including the given report zero at zero. All paid queries and outputs must be in the unit ball. The clean function on $\mathbb R^d$ is fixed before the private tape. Each error may react to past sites and replies and the present site. The fixed-batch sites may be correlated, repeated, arbitrarily close, and randomized privately. They must all be chosen before any paid reply.

**Safety applies to every** 1-strongly convex, 4-smooth objective whose global minimizer is in the ball. The output must never worsen the start. Even requiring nonincrease only in expectation on each stationary instance suffices for the fixed lower bound.

**Scoring uses a smaller class.** Take the supremum of expected gap over all admissible errors and functions with curvature in $[2.45,2.55]$ and starting gap $\Delta\le D=.00648$. These functions may be anisotropic and nonquadratic, with no distinguished subspace. The extra restrictions concern performance. A method permitted to rely on them for safety has a different information problem. This comparison does not give an unrestricted full-class separation at 128.

## Why fixed probes usually cannot move

The scored hard family consists of $f_u(x)=1.25\|x\|^2-.18u^\top x$ over all unit $u$. Its minimizer is $.072u$ and its gap is $D$. The oracle takes the linear term toward zero by up to $\delta$ at each site. It is a fixed field, independent of the tape. On any design whose chord slopes of that linear term are less than $\sqrt{3\delta}$, the [envelope construction](finite_audit.md#arbitrary-private-fixed-batch) produces a compatible stationary objective on the full class. A countable approximation using strict slack justifies the argument for safety in expectation, without choosing the scored objective after the tape.

There are at most 2,080 unordered chords including the origin. With a uniform hidden $u$, a given nonzero chord violates the slope test only if a spherical coordinate has magnitude at least $\sqrt{3\delta}/.18>.40457$. A [verified tail bound](band_check.py) puts the union probability below .00413. Averaging gives one fixed orientation with expected gap greater than $(1-.00413)D>.006453$. The curvature-band assumption enters only on the scored side.

## The two-batch policy

Let $n=62$, $r=n-1=61$, $R=.63$, $h=\sqrt{8\delta/3}$, and $L=2.55$. Place the $n$ unit vertices $a_i$ of a centered regular simplex in a Haar $r$-plane with projector $P$. Write $A$ for their column matrix, so $A\mathbf1=0$ and $AA^\top=(n/r)P$. Read $y_i$ at $Ra_i$. Set
$$
 Z=-\frac r{nR}\sum_i y_i a_i,\qquad v=Z/\|Z\|.
$$
Use a unit vector in the same plane on a zero estimate. Read $y_-,y_+$ at $-hv,hv$. Let
$$
 s=(y_--y_+)/(2h),\quad m=(|s|-\delta/h-.75h)_+,\qquad
 X=\operatorname{sign}(s)\min(1,m/L)v .
$$
Only the pilot needs private randomness. Both confirmation sites are inside the ball.

**Safety.** On the full class the two Taylor remainders lie in $[h^2/2,2h^2]$. If $m>0$, then $-\operatorname{sign}(s)\nabla f(0)^\top v\ge m$. Thus a step of length $l$ above decreases the value by at least $l(m-2l)>0$, since $L>2$. This argument holds for each tape even with arbitrary earlier reports. The implementation checks small differences on a floating-point scale. The theorem is for exact arithmetic.

## Why the pilot works over the entire scored class

Put $g=-\nabla f(0)$, $\mu=2.45$, $b=2\delta/h+.775h$. On the scored class the centered residual
$$
 F(a)=\{f(Ra)-f(0)+R g^\top a-1.25R^2\|a\|^2\}/R
$$
is $.05R$-Lipschitz in the unit ball, since the centered objective has gradient Lipschitz constant .05. The [spherical variance bound](../bounds.md) gives $\operatorname{Var}F(a_i)\le(.05R)^2/127$. Subtract its population mean inside the estimate using $A\mathbf1=0$. With $\|(r/n)A\|_{\rm op}=\sqrt{r/n}$, summing the marginal mean squares, then using the triangle inequality in mean square, gives
$$
 \mathbb E\|Z-Pg\|^2\le E^2
 =61(.05R/\sqrt{127}+\delta/R)^2<.001914 .
$$
Neither the values nor their errors need to be independent. The centered simplex is used to obtain the factor 61.

Set $q=g^\top v$. Distance to the nonnegative ray through $v$ is bounded by distance to $Z$. Hence
$$
 \mathbb E(q_+)^2\ge (61/128)\|g\|^2-E^2
                  \ge (61/128)\,2\mu\Delta-E^2 .
$$
In this display the expectation is of the squared positive part. On the scored class the central slope error has bound $\delta/h+.025h$, and $\|g\|\le\sqrt{2L D}<1$, so the cap at one does not bind. For $q>b$ the sign is positive and $q-b\le m\le q$. The clean decrease is at least
$$
 qm/L-m^2/(2L)=(q^2-(q-m)^2)/(2L)\ge(q^2-b^2)/(2L).
$$
For $q\le b$ safety suffices. Taking expectations and bounding a negative guarantee by zero, the final risk is at most
$$
 \Delta-\frac{(2\mu(61/128)\Delta-E^2-b^2)_+}{2L}.
$$
This is increasing in $\Delta$, so $D$ gives the worst upper bound. The [rational calculation](band_check.log) gives .006037856 after rounding up.

## Limits of transfer

This proof protects the full smooth class, yet performance depends on curvature. A [same-gap example](finite_audit.md) with curvature 1 defeats the direction test at this noise scale. It does not contradict the theorem. On an isotropic objective the central difference is exact up to noise, but a weak pilot projection can still fall below the threshold $\sqrt{6\delta}$ under adverse errors. On general functions the two sides of the line can also have different curvature. Both effects are relevant to empirical transfer.
