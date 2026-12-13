# The cubic loss above the quadratic benchmark

[Exact batch curve](batch.md) · [Angular lower bound](nested.md) · [Adaptive recursion](extrapolate.md) · [Radius control](extrapolate-noise.md)

Use exact values, $s=k/d\to0$ and $k/\log d\to\infty$. Write $V_B$ for the private nonadaptive minimax gap and $V_A$ for the unrestricted adaptive value. The unknown objective is 1-strongly convex and 4-smooth with minimizer in the unit ball. Queries and the output are also in the ball. In the [quadratic problem](bounds.md) the value is exactly $2(1-s)$.

For the full smooth class with the **additional condition** $k^3/d^2\to\infty$ for the last inequality only,
$$
 \boxed{\quad V_B=2(1-s)+(9/32+o(1))s^3,\quad
 \frac9{512}\le\liminf\frac{V_A-2(1-s)}{s^3}
 \le\limsup\frac{V_A-2(1-s)}{s^3}\le\frac3{32}.\quad} \tag{1}
$$
The fixed-batch equality and lower coefficient $9/512$ hold throughout $k/\log d\to\infty$. The upper coefficient $3/32$ is proved here only for $k\gg d^{2/3}$. The later [shifted-simplex argument](pilot.md) improves the adaptive coefficients to $79/400$ over the full range and $3/64$ under the extra condition. It permits $c=o(s^{3/2})$. When the extra condition holds, n fixed equal batches permit the coefficient $(9/32)(n+1)(2n+1)/(6n^2)$. The improvement concerns the **excess over the quadratic value**. Both total gaps approach 2.

## 1. The lower bound for a single batch

Fix $0<\gamma<1$ and choose a Haar orthonormal pair $e,w$. Set
$$
 \ell=3/4,\qquad b=(1-\gamma)\ell s/2,\quad A=\sqrt{1-b^2},
 \quad u=Ae+bw,\quad q=b(e+w),\quad g=u-q.
$$
For $r=b\sqrt s\,\gamma/4$, put $K=\operatorname{conv}(r\mathbb B\cup\{q\})$. As in [the angular construction](nested.md), define
$$
 R(x)=\max_{p\in K}\{\langle p,x\rangle-\|p\|^2/(2\ell)\},\qquad
 f(x)=2\|x\|^2-4g^\top x-4R(x).
$$
Here $\nabla R(x)=\Pi_K(\ell x)$, ensuring the curvature bounds and $f(0)=0$. At u, $q^\top(u-q/\ell)=b(A+b)-2b^2/\ell\sim b$, strictly larger than $r\|u-q/\ell\|=o(b)$. Thus q is the maximizing point there and u is the minimizer.

Simulate every response by replacing K with the inner ball. For a nonzero site x this is exact whenever $q^\top x/\|x\|\le r$. Indeed either $\ell x$ belongs to the ball or its radial projection also satisfies the projection condition against q. Conditional on the learner's tape, all k sites are fixed, and $q/\|q\|$ is uniform on the sphere. The union bound on failure is at most $2k\exp[-(d-1)\gamma^2s/64]=o(s^3)$ by the growth hypothesis. The simulation reveals at most Pe for P a padded projector of rank k containing all sites, independent of the hidden vectors. Simulated outputs can always be defined inside the unit ball.

Set $x_*=A Pe$. With failure probability $o(s^3)$,
$$
 q^\top(x_*-q/\ell)>r\|x_*-q/\ell\|. \tag{2}
$$
To see this, $\|Pe\|^2/s$ tends to one with deviations by any fixed positive amount of probability at most $\exp(-\Omega(k))$, by the ratio of independent chi-square variables with k and $d-k$ degrees. Conditional on e, $w^\top Pe$ is a sphere coordinate times a factor at most $\|Pe\|$, so $|w^\top Pe|/s$ has the same exponential control away from zero on $\|Pe\|\le2\sqrt s$. Divide both sides of (2) by $bs$. The left converges to $1-(1-\gamma)=\gamma$, the right to $\gamma/4$, proving the claim.

Thus q maximizes in R at both $x_*$ and u. The objective value and gradient at $x_*$ agree, after subtracting $f(u)$, with those of $2\|x-u\|^2$. The tangent there lower bounds the true gap at the simulated output. The exceptional cost is $o(s^3)$ since all points have bounded norm. Conditional on the tape and Pe, $\mathbb E[u]=x_*$, so the tangent's expected linear term is zero before discarding exceptions. This yields
$$
 V_B\ge2\mathbb E\|x_*-u\|^2-o(s^3)=2(1-s)+2b^2s-o(s^3).
$$
Let $\gamma$ decrease to zero. The matching upper bound is the [finite-dimensional batch inequality](batch.md), since $\theta(s)/s\to3/8$. The unrestricted adaptive lower in (1) uses the [delayed disclosure argument](nested.md#the-order-of-the-penalty-when-the-sampling-fraction-is-small).

## 2. The upper bound with feedback

Split k calls into n blocks as evenly as possible. The first block uses the initial value and forward differences. Later blocks center their own readings, each losing one rank. One can instead center every block, which simplifies notation. Use the latter convention here, so $r_j=b_j-1$ when $b_j$ readings are bought. With exact readings take radii to zero in the infimum at each d. This transfer costs no extra observations. The [uniform cap bound](extrapolate-noise.md) uses only that the measured fraction is at most one half. Its exceptional probability $4\exp(-d/1260)$ is $o(s^3)$. It therefore applies also with this shorter budget.

Let $m_j=d-\sum_{i<j} r_i$, $\rho_j=r_j/m_j$, and $p_j=\sum_{i\ge j} r_i/m_j$. The [recursion](extrapolate.md) provides ideal progress $S_j$ in half-gap units. Write $\delta_j=\beta_j-1$. We have
$$
 S_j=(1-\rho_j)S_{j+1}+\rho_j(1-\delta_j^2),\qquad
 0\le\delta_j\le\frac{p_j}{8/3-p_j}.
$$
This gives the finite-rank accounting identity
$$
 2(1-S_1)-2(1-s)=\frac{2n}d+2\sum_{j=1}^n\frac{r_j}{d}\delta_j^2. \tag{3}
$$
For fixed n, $p_j/s\to(n-j+1)/n$. Dividing the second term by $s^3$ gives a limsup at most
$$
 2(3/8)^2\,\frac1n\sum_{j=1}^n\left(\frac{n-j+1}{n}\right)^2
 =\frac9{32}\frac{(n+1)(2n+1)}{6n^2}.
$$
The first term divided by $s^3$ equals $2nd^2/k^3$. This vanishes for fixed n under the stronger budget hypothesis. Take n arbitrarily large after the dimension limit to obtain $3/32$. This proves (1) in its stated range.

The accounting in (3) matters even when only values free of error are used. Computing the gradient projection at an unobserved anchor by one-sided differences costs a reading of the anchor unless another argument supplies its value. Using the known origin value saves one lost rank in the first block. That change alone cannot establish the same upper coefficient for $k=O(d^{2/3})$.
