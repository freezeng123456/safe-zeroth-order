# A hidden low-curvature direction defeats adaptive safety

At $d=128$, $k=64$, $\delta=.02/\sqrt{128}$ and $D=.00648$, no safe policy can guarantee an expected gap below $.006453$ on all quadratics with starting gap at most $D$. The [narrow-band advantage](band.md) cannot transfer at that target. Even a fully sequential policy with private randomness obeys these lower bounds.

| Fixed spectrum before an unknown rotation | Upper bound on average movement probability | Lower bound on worst expected gap |
|---|---:|---:|
| One eigenvalue 1, all others 4 | .000623 | .00647846 |
| One eigenvalue 1, any other 127 in $[3.55,4]$ | .01110 | .00645436 |

The movement column averages over uniform rotations and the policy tape. The gap column holds for some fixed rotation, with expectation over the tape alone. In particular, the second row allows 63 eigenvalues 3.55 and 64 eigenvalues 4 in addition to the hidden eigenvalue 1. The [rational check](span_check.py) uses only the standard library.

## Conditions and the scored family

A policy gets $y(0)=0$, makes at most $k$ queries in the unit ball and outputs $X$ there. Each error is bounded by $\delta$, including at zero. The clean function is fixed before the private randomness. Errors may respond to the history and current query. Our lower bound uses a deterministic field. Only one consequence of safety is needed. On every 1-strongly convex, 4-smooth function minimized at zero, for every admissible error law, $\mathbb E[f(X)-f(0)]\le0$. This forces $X=0$ almost surely by strong convexity. The claim therefore applies also to pathwise safety on the full class.

Take $\alpha=3$ in the first row and $\alpha=2.55$ in the second. In fixed coordinates let $H_0$ be diagonal with first entry 1 and remaining entries in $[1+\alpha,4]$. Rotate by $O$, writing
$$
 u=Oe_1,\qquad H=OH_0O^\top,\qquad M=H+\alpha uu^\top.
$$
Both $M$ and $H$ are fixed before the policy tape. Write $\gamma=\sqrt{2D}$ and $g(t)=\alpha t^2/2+\gamma t$. The scored objective is
$$
 f(x)=\tfrac12 x^\top M x-g(u^\top x)=\tfrac12 x^\top Hx-\gamma u^\top x .
$$
Its minimum occurs at $\gamma u$ in the ball and its starting gap is $D$. The scoring offset is exactly zero.

## A single field hides many transcripts

Choose $p_0=.694529$ or $.6406$ respectively. Define
$$
 E_-=\frac{D}{\alpha},\quad E_+=\frac{Dp_0}{\alpha(1-p_0)},\quad
 t_*=\frac{\gamma p_0}{\alpha(1-p_0)},\qquad
 b=\frac{E_- - E_+}{2}.
$$
The following scalar function is convex and continuously differentiable with $j'(0)=0$ and $0\le j''\le\alpha/p_0$ almost everywhere.
$$
 j(t)=
 \begin{cases}
 g(t)+E_-, & t\le-\gamma/\alpha,\\
 0, & -\gamma/\alpha\le t\le0,\\
 \alpha t^2/(2p_0), & 0\le t\le t_*,\\
 g(t)-E_+, & t\ge t_* .
 \end{cases}
$$
The values and derivatives agree at all joins. On the middle pieces $j-g$ decreases from $E_-$ to $-E_+$, and the outer pieces keep it in that interval. For any vector $v$ write
$$
 F_v(x)=b+\tfrac12 x^\top Mx-j(v^\top x).
$$
Set $y(0)=0$ and use $y(x)=(f(x)+F_u(x))/2$ everywhere else. Its deviation from each of $f,F_u$ away from zero is at most $(E_-+E_+)/4=D/[4\alpha(1-p_0)]<\delta$. At zero, $|b|<\delta$. All inequalities have strict slack. The report field depends on the rotation alone.

For any subspace $S$ with $p=\|P_Su\|^2\le p_0$, put $v=P_Su$. Then $F_v=F_u$ throughout $S$. Since $(1+\alpha)I\preceq M\preceq4I$ and the curvature removed by $j(v^\top x)$ is at most $(\alpha/p_0)\|v\|^2\le\alpha$, $F_v$ is 1-strongly convex and 4-smooth globally. Its minimizer is zero. Thus the whole transcript on $S$ fits a stationary objective.

**Expected safety with private randomness.** Fix $O$ first. For each member $w$ of a countable dense subset of $\{\|v\|^2\le p_0\}$, clip the same field $y(x)$ to $[F_w(x)-\delta,F_w(x)+\delta]$. This keeps the supplied zero unchanged. Each such stationary experiment outputs zero on a probability-one set of tapes. Intersect these sets. On a tape in the intersection, whenever the original queries are contained in a good $S$, strict slack at their finitely many sites allows one dense member $w$ sufficiently close to $P_Su$ that clipping changes none of their replies. Induction through the adaptive queries gives the identical transcript and output on that tape. Therefore the original output must be zero there. This avoids selecting a stationary instance after the private tape to invoke an expectation guarantee.

## The adaptive span and the tail

For averaging, let $O$ be Haar independent of the tape. Condition initially on the tape. Maintain an orthonormal list $a_i$ in physical coordinates. Whenever a query leaves the current span, append its normalized orthogonal residual. In the analysis expose the full body coordinates $z_i=O^\top a_i$ at each append. They suffice to compute every reply in the enlarged span, including the anisotropic background term. Queries in the span reveal no further information about $O$. After stopping, pad the list to length $k$ by a deterministic orthonormal completion rule that uses only the list.

Given all preceding pairs $(a_i,z_i)$, the remaining restriction of $O$ is a uniform isometry between the orthogonal complements. The next $a_i$ is fixed by the revealed data and tape, so $z_i$ is uniform on the remaining body sphere. This follows inductively by conditioning a Haar isometry on one vector and its image. In particular the $z_i$ form a Haar frame even with adaptive choices of $a_i$. For the padded physical span $S$,
$$
 p=\sum_{i=1}^k (e_1^\top z_i)^2\sim\operatorname{Beta}(k/2,(d-k)/2)=\operatorname{Beta}(32,32).
$$
This also bounds the true queried projection when the policy stops early. Given all pairs and the tape, $u=P_Su+\xi$ where $\xi$ is uniform of radius $\sqrt{1-p}$ in $S^\perp$. The output is fixed under this conditioning.

On $p\le p_0$ there is zero gain almost surely by the preceding safety argument. On $p>p_0$ use $H\succeq(1+\alpha)I-\alpha uu^\top$. Writing $v=P_Su$, the conditional expectation of $uu^\top$ equals $vv^\top+(1-p)P_{S^\perp}/(d-k)$. The conditional mean gain is therefore at most
$$
 \gamma v^\top X-\tfrac12(1+\alpha)\|X\|^2
 +\tfrac\alpha2\left((v^\top X)^2+\tfrac{1-p}{d-k}\|P_{S^\perp}X\|^2\right)
 \le D\,\phi(p),\qquad
 \phi(p)=\frac{p}{1+\alpha(1-p)} .
$$
Indeed the perpendicular term has a negative net coefficient, and the remaining maximum is attained along $v$. This bound allows an output outside the queried span.

Consequently the worst expected gap is at least
$$
 D\left(1-\mathbb E[\mathbf1_{\{p>p_0\}}\phi(p)]\right).
$$
The supremum over fixed rotations dominates this average. For exact checks, majorize the convex $\phi$ by its secants on $[p_0,.75]$ and $[.75,1]$. The tail mass at $t$ is $T_{32,32}(t)$ and the tail first moment is $T_{33,32}(t)/2$, where
$$
 T_{a,b}(t)=\sum_{i=0}^{a-1}\binom{a+b-1}{i}t^i(1-t)^{a+b-1-i}.
$$
The relative expected gains are below $.00023636$ and $.003957$ respectively. Returning zero gives upper bound $D$. For the all-quadratic score this leaves an absolute minimax interval narrower than $.00000154$. It does not order adaptive and fixed designs within that interval.
