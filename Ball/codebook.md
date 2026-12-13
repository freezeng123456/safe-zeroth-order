# Safe feedback with a finite choice of query sequences

[Model](README.md) · [Per-run safety](safety.md) · [Batch inequality](batch.md) · [One-call safeguard](safe.md)

Use $k=\lfloor d/2\rfloor$, $\delta=c/\sqrt d$, $a=d\delta$. For each private tape, at most $2^B$ complete site sequences may occur as the replies vary. The output can use the complete real transcript. The clean objective is fixed before the private draw. Errors can react to revealed sites. Write $G$ for 2 minus the optimal worst expected gap under this restriction and safety $f(X)\le f(0)$ on every run.

For $c\to0$ and $1\ll B\ll d$ with $a=o(B)$, two rounds suffice for
$$
 \boxed{G\ \ge\ [4\log 2\,(1+1/\sqrt2)-o(1)]B/d.} \tag{1}
$$
Here and below $\log$ is natural unless the base is given. The last query alone yields the factor $4\log 2$. Spending its certified decrease on a further **unqueried** displacement yields the factor $1+1/\sqrt2$. Equation (1) is an achievable gain. When $a$ grows slowly the [safe batch](safety.md) can already beat this scale.

If $B/d\to r\in(0,\infty]$ and $c\to0$, set
$$
 s_r=\tfrac12(1-2^{-4r}),\qquad
 \theta(s)=\frac{3s}{4+\sqrt{16-12s+9s^2}}.
$$
Then $G\ge 2s_r[1-\theta(s_r)^2]-o(1)$. On unknown anisotropic quadratics the same construction with step factor one gives at least $2s_r-o(1)$. All these algorithms use polynomial work.

## 1. A product code for the last query

Write $g=-\nabla f(0)/4$, so $\|g\|\le1$. Choose positive integers $J,n,b$ with $n\ge2$, $m=Jn\le k-2$ and
$$
 J[b+\log_2(b+1)]\le B .
$$
Take $m+1$ Haar orthogonal probes of length $h=\min(1,\sqrt c)$, replacing $h$ by $1/d$ at zero error. With frame $Q$, centering matrix $C=I-\mathbf1\mathbf1^\top/(m+1)$ and reports $Y$, set
$$
 P=QCQ^\top,\qquad v=-QCY/(4h),\qquad p=m/d.
$$
The [centered reading bound](bounds.md#center-the-readings-to-cancel-a-common-unknown-offset) gives
$$
 (\mathbb E\|v-Pg\|^2)^{1/2}\le D
 =\tfrac38 h\sqrt{(m+1)/(d-1)}+\tfrac c{4h}\sqrt{(m+1)/d}.
$$
Split the range of $P$ into $J$ mutually orthogonal Haar marginal blocks of dimension $n$ by a fixed orthonormal basis in centered frame coordinates. Write $P_j$ for their projections. For each block let $e_j$ be the normalized $P_jv$ with an arbitrary unit fallback in that block. Round its length $\|P_jv\|$ to the nearest of $b+1$ equally spaced levels in $[0,\sqrt{n/d}]$, denoting the result by $l_j$. Put $w=\sum_j l_j e_j$.

Independently of the first reports, privately draw $2^b$ independent uniform unit vectors in each block and choose $U_j$ with the largest inner product with $e_j$. Let $q$ be the mean of that largest inner product for a fixed unit target. Put
$$
 s=pq^2,\qquad \beta=1+\theta(s),\qquad z=\beta q\sum_j l_j U_j. \tag{2}
$$
The only remaining query is at $z$. The bound $\|z\|\le\beta q\sqrt p<1$ is deterministic. With all private choices fixed in advance, the query has at most $[(b+1)2^b]^J$ possible locations. The codebooks are hidden until the first reports are complete, so even malicious first-round errors cannot select for unfavorable codebooks.

One choice for all the limits is to set $B'=\lfloor\min(B,d\sqrt{\log_2 d})\rfloor$, $J=\lceil B'/\log_2 d\rceil$, $n=\lfloor(k-2)/J\rfloor$, $b_0=\lfloor B'/J\rfloor$ and $b=b_0-\lceil\log_2(b_0+1)\rceil$. For sufficiently large d these give $p\to1/2$, $n,b\to\infty$, $Jb\sim B'$. Direction search takes $O(m2^b)=O(d^2)$ arithmetic in block coordinates, in addition to the Haar frame construction. The cosine $q$ is a scalar distributional constant. The asymptotic guarantees also hold with $q$ in (2) replaced throughout the algorithm by $\sqrt{1-2^{-2b/n}}$ since their ratio tends to one.

## 2. The effective sampling fraction

If $M$ is the maximum of $2^b$ independent first coordinates on the unit sphere in $\mathbb R^n$, then as $b,n\to\infty$,
$$
 q^2=(\mathbb E M)^2\sim1-2^{-2b/n},\qquad M/q\to1\quad\text{in }L^2. \tag{3}
$$
For completeness, the coordinate density is a constant of order $\sqrt n$ times $(1-x^2)^{(n-3)/2}$ on $(-1,1)$. For $0<x<1$, $nx^2\ge1$, the upper tail is between two positive absolute multiples of
$$
 \frac{(1-x^2)^{(n-1)/2}}{x\sqrt n}.
$$
Integrate with weight $t/x\ge1$ for the upper bound. For the lower bound use the interval from $x$ to $x+(1-x^2)/(4nx)$. Thus for $b/n\to r_0\in(0,\infty]$ the maximum converges in probability to $\sqrt{1-2^{-2r_0}}$ by testing fixed thresholds. For $b/n\to0$, thresholds $(1\pm\epsilon)\sqrt{2b\log2/n}$ have log tail $-[(1\pm\epsilon)^2+o(1)]b\log2$. The maximum divided by $\sqrt{2b\log2/n}$ converges to one in probability. Its fourth moments are bounded by integrating the union bound on the two-sided tails above twice this scale. This proves (3), including by subsequences.

Consequently $s\to s_r$ at proportional or larger budgets. At sublinear budgets $s\sim 2B\log2/d$. The rounded estimate satisfies
$$
 (\mathbb E\|w-Pg\|^2)^{1/2}
 \le E:=2D+\sqrt p\left(\sqrt{2/n}+1/(2b)\right)=o(1). \tag{4}
$$
Indeed rounding is nearest-point projection onto the allowed block lengths with arbitrary directions. Compare first with a nearest point to $Pg$ and use the triangle inequality. In each block, clipping $\|P_jg\|$ costs at most its distance from $\sqrt{n/d}\|g\|$. This distance has mean square at most $2\|g\|^2/d$ by the sphere projection variance $2n(d-n)\|g\|^4/[d^2(d+2)]$ for the squared norm, dividing by $(n/d)\|g\|^2$ when $g\ne0$.

Conditional on the first round, rotation symmetry and orthogonality give
$$
 \mathbb E[z\mid Q,Y]=\beta q^2 w,\qquad \|z\|^2=\beta^2 q^2\|w\|^2.
$$
Thus both the linear and squared terms in the [batch inequality (2)](batch.md#1-an-inequality-that-keeps-the-change-of-curvature) acquire factor $q^2$. In detail let $t=\theta(s)$, $u=\arg\min f$, $w_0=u-t(u-g)$ and $C_t=4t(2-t)/3$. Dropping the last negative term gives
$$
 \mathbb E[f(z)-f(u)]/2
 \le \|u\|^2-C_t\|u-g\|^2
 +q^2\mathbb E[\beta^2\|w\|^2-2\beta w_0^\top w].
$$
At $w=Pg$ the right side is $(1-C_t)\|u\|^2$ by $\mathbb EP=pI$ and $C_t=s(1-t^2)$. Perturbing by (4) and applying the [one-call safeguard](safe.md) at $z$ proves the finite bound
$$
 \mathbb E[f(X)-f(u)]\le 2[1-s(1-t^2)]
 +q^2[4\beta(\beta+1)\sqrt p E+2\beta^2 E^2]+4\delta. \tag{5}
$$
For quadratics use $\beta=1$. The ordinary smoothness inequality gives mean gap at most $f(0)-f(u)-2s\|g\|^2+2q^2 E^2$ before safeguarding. The [spectral bound](bounds.md#a-single-projection-inequality) yields $2(1-s)+2q^2E^2+4\delta$ afterwards.

## 3. Turning a certified decrease into extra progress

Use this output rule instead of the segment safeguard for (1). Let $e=v/\|v\|$, with a unit fallback at zero. For the last report $Y(z)$ set
$$
 M_0=[-Y(z)-2\delta]_+,\qquad
 L=\min\{1-\|z\|,\ M_0/[4(1+\|z\|+M_0)]\}.
$$
If $M_0=0$ return zero. Otherwise return $X=z+Le$. The clean decrease at $z$ is at least $M_0$ whenever $M_0>0$. By smoothness the last displacement costs at worst $4(1+\|z\|)L+2L^2\le M_0$. This proves safety on every run. No code bits are required for $e$ or $L$.

To prove (1), consider any sequence of objectives and error rules. If $f(0)-f(u)\le2-4s$, safety already suffices. Otherwise $\|g\|\to1$ by the [starting gap bound](bounds.md#a-single-projection-inequality). Here $q\to0$, $\beta\to1$, and $\delta=o(s)$. Projection concentration and (4) yield
$$
 g^\top e\to1/\sqrt2,\qquad
 \|z\|^2/s\to1,\qquad g^\top z/s\to1
 \quad\text{in probability}. \tag{6}
$$
For the last assertion, given the first round, the second moment of $(U_j-qe_j)^\top h$ for any block vector $h$ is bounded by
$$
 [\operatorname{Var} M+1/(n-1)]\|h\|^2=o(q^2)\|h\|^2
$$
by (3) and $nq^2\to\infty$. Summing with weights $l_j$ and using Cauchy–Schwarz gives $g^\top z=\beta q^2(g^\top w+o_{L^2}(1))$. Now $g^\top w=p+o_{L^2}(1)$. The first assertion uses the unrounded estimator bound $D$ and $\|Pg\|^2-p\to0$ in mean square.

By (6), smoothness gives $f(0)-f(z)\ge4g^\top z-2\|z\|^2\ge(2-o(1))s$ with probability tending to one. Hence $M_0\ge(2-o(1))s$ on the same event. Also $M_0\le4\|z\|=o(1)$ deterministically by convexity. Thus $L\ge(1-o(1))s/2$, and
$$
 f(z)-f(X)\ge L[4g^\top e-4\|z\|-2L]\ge(\sqrt2-o(1))s
$$
with probability tending to one. On all other runs safety bounds the decrease below by zero. This proves (1) uniformly by the arbitrary-sequence argument.

More generally, if $c\to0$, $\delta/s\to\lambda<1/2$ and $1\ll B\ll d$, the same proof gives $G\ge [2+(2-4\lambda)/\sqrt2-o(1)]s$. The unqueried gain then uses only the portion of the decrease certified after both error intervals are allowed for.

## 4. Opposite probes near the noise threshold

Assume $c\to0$, $1\ll B\ll d$, $\delta/s\to\lambda\ge0$, with $s\sim 2B\log2/d$. Replace $k-2$ by $k-3$ in the dimension choice to allow two final calls. Set $T=\sqrt s$ and $D_*=z/\|z\|$ with a fixed unit fallback. For fixed $0<\alpha\le\gamma$, $\alpha\le1$, define
$$
 R=4-\frac\alpha2-\frac{3\gamma^2}{2(2\gamma-\alpha)}-\frac{2\lambda}{\gamma}.
$$
If $R>0$, the two-probe rule below gives
$$
 \boxed{G\ge s\alpha[4-2\alpha+R/\sqrt2-o(1)] .} \tag{7}
$$
At $\alpha=1$, $\gamma=2$, one has $R=3/2-\lambda$. At $\gamma=8/3$ and $\alpha\downarrow0$, $R\to2-3\lambda/4$. Thus every $\lambda<8/3$, equivalently a limiting $a/B<16\log2/3$, permits a gain of order at least $B/d$.

**Certification.** Query $\pm\gamma T D_*$ and denote their replies by $Y_+,Y_-$. Take $d$ large enough that $\gamma T\le1$. The pair is determined by the same direction index and rounded lengths as (2), so the number of site sequences is unchanged. With $x=\alpha T D_*$, replace $z$ by $x$ in the output rule of Section 3 and use
$$
 M_0=s\alpha\left[-\frac{Y_+-Y_-+2\delta}{2\gamma s}
               -\frac\alpha2-\frac{3\gamma^2}{2(2\gamma-\alpha)}\right]_+ .
$$
Indeed for $\psi(t)=f(TD_*t)/s$ one has $1\le\psi''\le4$ almost everywhere and
$$
 \frac{\psi(\alpha)-\psi(0)}\alpha
 -\frac{\psi(\gamma)-\psi(-\gamma)}{2\gamma}
 \le \frac\alpha2+\frac{3\gamma^2}{2(2\gamma-\alpha)} . \tag{8}
$$
The left side is the integral of $\psi''(t)$ against a piecewise linear weight
$$
 K(t)=
 \begin{cases}
 (t+\gamma)/(2\gamma),&-\gamma\le t\le0,\\
 1/2-t(1/\alpha-1/(2\gamma)),&0\le t\le\alpha,\\
 (t-\gamma)/(2\gamma),&\alpha\le t\le\gamma .
 \end{cases}
$$
The integrals of $K$ and $K_+$ are $\alpha/2$ and $\gamma^2/[2(2\gamma-\alpha)]$, respectively. This proves (8), so whenever $M_0>0$ the decrease at $x$ is at least $M_0$. Both first-round and validation errors may be reactive.

**Why the secant is accurate.** As in Section 3, it suffices to treat starting gaps above $2-4s$. By (6), $g^\top D_*/T\to1$ in probability. We also have a coupling with a marginally uniform sphere vector $W$ satisfying $\|D_*-W\|=o_{\Pr}(1)$. To see this, write
$$
 U_j=M_j e_j+\sqrt{1-M_j^2}\,V_j .
$$
Given the first round, the $V_j$ are independent uniform unit vectors in the respective block complements of $e_j$, independent of the winning cosines $M_j$. Replace each $M_j$ by an independent ordinary sphere coordinate $H_j$ in dimension $n$, giving vectors $U_j^0$. Their conditional law is uniform and independent in the frame blocks, independent of the reports given $Q$. Therefore $W=J^{-1/2}\sum_j U_j^0$ is marginally uniform by the Haar frame. The mean squared distance between $W$ and $J^{-1/2}\sum_j U_j$ tends to zero by (3), $q\to0$ and $\mathbb E H_j^2=1/n$. Finally,
$$
 \sum_j(l_j-\sqrt{n/d})^2=o_{\Pr}(1)
$$
by (4), the block norm variance estimate there and $\|g\|\to1$. Normalizing establishes the coupling, including negligible probability of the fallback.

For unit $v_0$, set
$$
 A(v_0)=\frac{f(\gamma T v_0)-f(0)-\gamma T\nabla f(0)^\top v_0}{s}.
$$
This function has Lipschitz constant at most $4\gamma^2$ on the unit ball by smoothness. As the objective was fixed before the private draws, spherical Poincaré and symmetry give $A(W)-A(-W)=o_{\Pr}(1)$. The coupling therefore shows
$$
 \frac{\psi(\gamma)-\psi(-\gamma)}{2\gamma}
 =-4g^\top D_*/T+o_{\Pr}(1)=-4+o_{\Pr}(1).
$$
The errors in the two validation replies can increase the certified slope upper bound by at most $2\delta/(\gamma s)$. Consequently $M_0\ge s\alpha[R-o(1)]$ with probability tending to one. Smoothness gives a decrease at $x$ of at least $s\alpha[4-2\alpha-o(1)]$ on that event. The additional displacement recovers at least $s\alpha[R/\sqrt2-o(1)]$ by Section 3, and safety handles the exceptional runs. This proves (7).
