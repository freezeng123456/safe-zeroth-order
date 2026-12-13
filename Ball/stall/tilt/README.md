# Checking a 59-direction estimate against a 30-direction fallback

At d=128 with 64 paid values, the tilted method can exploit 59 directions on a scalar quadratic and has a guarantee on every quadratic spectrum. **The stronger uniform certificate comes from improving the verification step on the original 31 pairs.** The extra directions helped on the scalar test but cost one useful pair on the broad spectrum.

Use the [Window game](../window.md). The function is fixed before drawing the private frame. It is 1-strongly convex and 4-smooth on all space, with unconstrained minimizer in the unit ball. All queries and outputs stay in that ball. The supplied zero report has unknown error. All errors, including those reacting to previous observations and the current query, have magnitude at most $\delta=.02/\sqrt{128}$. Require pathwise nonincrease throughout this full class. Score the supremum $W$ of expected clean final gap over the indicated subclass with starting gap $\Delta\le D=.02592$ and all admissible errors.

| Two-batch method | Scored objectives | Upper bound on W | Lower bound on (D−W)/D |
|---|---|---:|---:|
| [Tilt](tilt.py) | All quadratics | .02540983 | 1.9682% |
| Tilt | Linear term plus any even component | .02541054 | 1.9655% |
| [Sec31](secant.py), radius 1 | Linear term plus any even component | .02516888 | 2.8978% |
| Sec31, radius .43 | Local odd residual L ≤ .25 | .02553141 | 1.4992% |
| Sec31, radius .34 | Local odd residual L ≤ .5 | .02575824 | .6240% |

The reductions apply to worst expected gap under a ceiling, not pointwise percentages for every smaller gap. The 59-direction certificate uses only the accuracy of the primary estimate. It gives no guaranteed advantage over Sec31. Both solvers also have an exact-data mode. The table concerns positive noise.

## A larger safe step from the same opposite readings

Write $g=-\nabla f(0)$, $q=g^\top v$, $h=\sqrt{8\delta/3}$ and $B=\sqrt{6\delta}=3h/2$. For a unit ray $v$ set
$$
 m=\left(\frac{y(-hv)-y(hv)}{2h}-\frac\delta h-\frac{3h}4\right)_+,
 \qquad t=\min\{m,(m+B/2)/4,1\}.
$$
Return $tv$. The code uses $3h/4$ in place of $B/2$, retaining this identity when a small positive $h$ is used for exact readings.

For $m>0$, Taylor bounds give $q\ge m$. If $m>B/2$, then $t\le m/2$ suffices for safety by smoothness. When $m\le B/2$, use the same curvature on overlapping portions of the verification and output intervals. For $F(s)=f(sv)$ and $0\le x\le h$,
$$
 F(x)-F(0)\le -mx+x^2\left(\frac12+\frac{3h}{4(2h-x)}\right)
 \quad(m>0).
$$
Indeed subtract $x(F(h)-F(-h))/(2h)$ from the increment. The weight of $F''(s)$ on $[-h,0]$ is $x(h+s)/(2h)$ and on $[0,h]$ is $(x-s)_+-x(h-s)/(2h)$. Use $1\le F''\le4$ almost everywhere. Unit curvature contributes $x^2/2$. The extra three units on positive weights contribute $3xh/4$ on the left and three times a triangle of area $x^2h/[4(2h-x)]$ on the right. The left contribution cancels the $3h/4$ slope allowance. At $x=t\le B/4=3h/8$, the coefficient is at most $25/26$, and $t\le m$. The zero-margin case returns zero.

## Two candidate directions

Draw 60 orthonormal Haar columns $u_i,v_i$, $1\le i\le30$. Use $r=.95$, $a=.015$ and 60 readings $y_i^\pm=y(\pm r u_i+a v_i)$. Write
$$
 A_i=(y_i^- -y_i^+)/(2r),\qquad b_i=(y_i^-+y_i^+)/2,
 \quad Z=\sum_i A_i u_i,\qquad T=Z+\sum_i(\bar b-b_i)v_i/a.
$$
The last four readings check the unit directions of $Z$ and $T$, using $u_1$ for any zero estimate. Choose the larger margin, breaking ties toward $Z$. For a scalar quadratic with exact readings, $T$ is precisely the projection of $g$ onto 59 dimensions. A common offset cancels. For a general quadratic with Hessian $H$, the pair means include $(r^2 u_i^\top H u_i+a^2 v_i^\top H v_i)/2$. Dividing their variation by $a$ can overwhelm the secondary estimate. The primary slopes only incur $-a u_i^\top H v_i$ before noise.

Sec31 uses the original untilted 31 paired slopes and spends its two remaining calls on that one direction. Both methods fix every verification site before reading any verification report.

## Reduction to the primary angle

Suppose $f(x)+g^\top x$ is even. Let $q_1$ be the primary slope and $q$ the selected slope. Whenever $q_1>B$, the selected margin satisfies $m\ge q_1-B>0$ and $q\ge m+B/2$. Since $\|g\|^2\le8D$, the unit output cap is inactive. The decrease is at least $t(m+B/2-2t)$, an increasing function of $m$ equal to $m(B/2-m)$ up to $m=B/6$ and $(m+B/2)^2/8$ thereafter. Inserting $q_1-B$ gives the lower bound $\phi((q_1)_+^2)$ where
$$
 u=(s-B^2)_+,\qquad
 \phi(s)=u/8+(5/13-1/8)\min\{u,13 B^2/36\}.
$$
Indeed $(q_1-B)(2B-q_1)\ge (5/13)(q_1^2-B^2)$ up to $7B/6$. Above this threshold the bound is $(q_1^2-B^2/4)/8$. This comparison does not assume the winning ray actually has the larger clean slope.

Let $P$ project onto the primary span and $p=\|Pg\|^2/\|g\|^2$ with a fixed fallback axis when $g=0$. Distance from $Pg$ to the ray of $Z$ gives
$$
 (q_1)_+^2\ge 2\Delta p-\|Z-Pg\|^2.
$$
Since $\phi$ is increasing with Lipschitz constant $5/13$, the upper bound on the expected gap is maximized at the ceiling,
$$
 W\le D-\mathbb E\phi(2Dp)+(5/13)\mathbb E\|Z-Pg\|^2,
$$
using a uniform upper bound for the last term. For Tilt, $p\sim\mathrm{Beta}(15,49)$. Conditional on $u_i$, the cross term $u_i^\top (H-2.5 I)v_i$ has second moment at most $1.5^2/127$ by isotropy on $u_i^\perp$. Thus the squared error term is at most $30(1.5a/\sqrt{127}+\delta/r)^2$ by the $L^2$ triangle inequality. The [rational check](certify.py) integrates each positive part by binomial tails, with [results](certify.log).

For any even component, subtract $1.25\|x\|^2$ from it, obtaining an even function with 1.5-Lipschitz gradient. Its difference between $-ru_i+av$ and $ru_i+av$ divided by $2r$ is odd in $v$ and $1.5a$-Lipschitz by differentiation. Conditional on $u_i$, spherical Poincaré on the sphere of dimension 126 bounds its second moment by $(1.5a)^2/126$. This proves the [even extension](even_check.py). For Sec31, all even curvature cancels, leaving squared error at most $31\delta^2$ pointwise. [The checker](same_step.py) subtracts this before applying $\phi$ and integrates by lower sums.

For [local odd residual](../window.md) $L$ at the pilot radius $R$, write $\zeta=Lh^2/6$. On Sec31's sole ray the margin lies between $(q-B-\zeta)_+$ and $(q-B/2+\zeta)_+$. When $q>B+\zeta$, the step lies between the ideal step for slope $q-\zeta$ at minimum margin and $(q+\zeta)/4$. The latter endpoint is symmetric about $q/4$ with $(q-\zeta)/4$. Concavity of $t(q-2t)$ gives decrease at least $\phi((q-\zeta)_+^2)$. The map $s\mapsto\phi((\sqrt{s}-\zeta)_+^2)$ retains Lipschitz constant $5/13$ on nonnegative arguments. Charge pilot errors only when $2Dp>(B+\zeta)^2$ as in [Window](../window.md). The [checker](odd_check.py) uses the same spherical variance bound and lower sums.

## Frozen rank diagnostic

The [protocol](protocol.md) fixed 512 shared frames, three explicit objectives and four error laws. These are mechanism tests on known families. All values below use units of $10^{-6}$ in gap. Positive differences favor Tilt. Parentheses give paired standard errors.

| Shape and law | Tilt mean | Tilt p95 | Tilt max | Sec31 minus Tilt | Simplex34 minus Tilt |
|---|---:|---:|---:|---:|---:|
| Soft, exact | 20675 | 21809 | 22475 | +2461 (26) | −188 (8) |
| Soft, midpoint | 22250 | 23216 | 23769 | +2603 (32) | −161 (7) |
| Broad, exact | 23686 | 24468 | 25016 | −105 (5) | +900 (26) |
| Broad, midpoint | 25083 | 25920 | 25920 | −151 (10) | +744 (35) |
| Even nonlinear, exact | 23667 | 24448 | 24996 | −86 (5) | +224 (26) |
| Even nonlinear, midpoint | 25053 | 25920 | 25920 | −123 (10) | +278 (39) |

At the ceiling the augmented estimate won all 512 scalar draws under each law and none on either other family. On broad exact data the cost of tilting relative to the 62-call Sec30 control was 22 units. Giving up the 31st primary axis cost another 83. On midpoint data Sec31 improved the original Window step by 390 units on the broad spectrum. Unprotected Fixed32 beat Tilt by 1550 units in that cell, then regressed on every stationary alternating trial on each family. Its largest stationary increase was $9.66\times10^{-6}$ rounded up. No protected method regressed.

[Full paired results](scores.csv) · Raw arrays (archived path `raw.npz`) · [Run code](diagnostic.py) · [Smoke checks](smoke.py). The first audit stopped before scoring because the test harness drew a 61-column Gaussian array where the solver drew 60. The [original hash](protocol.sha256), [failed implementation](diagnostic_pre.py) and log (archived path `preaudit.log`) are retained. The [run hash](run.sha256) records the corrected harness, which draws 60 columns and appends one independent column for the simplex control. No solver, prediction or task changed.
