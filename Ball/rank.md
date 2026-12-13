# A later anchor can measure a fresh coordinate

[Model](README.md) · [Small-budget bounds](few.md) · [Angular lower bound](nested.md)

Let $s=k/d\to0$ and $k/\log d\to\infty$. For exact readings on the full smooth class, two private batches give
$$
 \boxed{\limsup\frac{V_{\rm two}-2(1-s)}{s^3}\le \frac{27}{128}
 <\frac9{32}=\lim\frac{V_{\rm batch}-2(1-s)}{s^3}.}
$$
There is no condition on $k^3/d^2$. This proves a strict improvement even when spending one call on an anchor alone would overwhelm the entire cubic term. With causal errors at scale $c_d=o(s^2)$, [Section 7](#7-recovering-both-batch-means-with-small-causal-errors) proves strict improvement throughout this range. [Section 6](#6-moving-the-queries-farther-when-separate-batches-are-affordable) improves the coefficient to $3/64$ when $k^3/d^2\to\infty$ and permits the same noise scale.

## 1. A paid reading with two uses

Write $\ell=3/4$, $b=\ell/2$, $M=\ell/4$. Fix $0<\tau^2<1/2$ and $\tau>0$. Let $g=-\nabla f(0)/4$. Take a Haar orthonormal frame with $k$ columns split into a pilot projector $P$ of rank $m=\lfloor k/2\rfloor$, one direction $a$, and a projector $Q$ onto the last $k-m-1$ columns. Set
$$
 L=\sqrt{40\log d/d},\qquad
 z=(1+bs)Pg,\qquad y=z+\tau\sqrt s\,a .
$$
The first batch computes $Pg$ in the limit of $m$ forward differences from the known origin. The second batch buys the value at $y$ and one forward probe from $y$ per column of $Q$. Form
$$
 h_a=\operatorname{clip}_{[-L,L]}\!
 \left(\frac{2\|y\|^2-f(y)+f(0)-4g^\top z-2Ms^2}{4\tau\sqrt s}\right),
 \qquad
 X=z+h_a a-(1+bs/2)Q\nabla f(y)/4 . \tag{1}
$$
Here $g^\top z=(Pg)^\top z$ is known. The reading at $y$ supplies both the common starting value for the last differences and an estimate of one new coordinate. The total cost is $m+1+(k-m-1)=k$.

For implementation cap $z$ at radius $1/2$ and project $X$ to the unit ball. For large $d$ this leaves room for every query. At each fixed $d$ the capped rule is a uniform limit of legal value rules. The directional Taylor errors are bounded by twice the probe length, and all divisions outside the differences have fixed positive denominators. Both projections and clipping are continuous and nonexpansive. The ideal uncapped formulas for $z,X$ with clipping of $h_a$ retained suffice for the proof. Indeed $\|g\|\le1$ and, conditionally on $P,a$, $Q$ projects a bounded gradient onto a fresh Haar subspace. Spherical projection tails imply that both caps are inactive except with probability $O(e^{-c k})=o(s^j)$ for any fixed $j>0$. Even the uncapped points and gaps are uniformly bounded. Below, $c$ in tail estimates denotes a positive constant.

## 2. The correction to a quadratic

Define
$$
 H(x)=\frac{2\|x-u\|^2-f(x)+f(u)}4,\quad R(x)=-\nabla H(x),\quad
 q=R(0)=u-g,\quad D(x)=H(x)-H(0)+q^\top x .
$$
The nonnegative convex function $H$ is $\ell$-smooth with $H(u)=0$. Thus $D\ge0$, $\|R(x)\|^2\le2\ell H(x)$, and
$$
 H(v)\ge H(x)-R(x)^\top(v-x)+\frac{\|R(x)-R(v)\|^2}{2\ell}. \tag{2}
$$
This follows by subtracting the tangent at $x$ and taking a descent step of size $1/\ell$ from $v$. Also $\sqrt H$ is $\sqrt{\ell/2}$-Lipschitz by smoothness and the gradient bound. The unclipped estimate in (1) equals
$$
 g^\top a+\frac{D(y)-Ms^2/2}{\tau\sqrt s}.
$$
The last term of $X$ equals $(1+bs/2)Q(u-R(y))$ since $Qy=0$.

Put $T=P+aa^\top+Q$, $U=Tu$ and $E_X=\mathbb E\|X-U\|^2$. Orthogonality gives the identity
$$
 \tfrac12\mathbb E[f(X)-f(u)]=(1-s)\|u\|^2+E_X-2\mathbb E H(X). \tag{3}
$$
It suffices to consider arbitrary sequences of objectives for which the left side is at least $1-s$. Bounded gradients and the fresh frame give $\mathbb E\|X\|^2=O(s)$ and $E_X=O(s)$. Hence $\|u\|\to1$, $\mathbb E H(X)=O(s)$ and $H(0)=O(s)$ by Lipschitz continuity of $\sqrt H$. In particular $\|g\|\to1$.

## 3. Comparing the displaced anchor to the final projection

Write $\widehat g=g/\|g\|$, $W=y-(\widehat g^\top y)\widehat g$, $v=sg+W$. Fix $\lambda$ with $\sqrt{1/2+\tau^2}<\lambda<1$ and let
$$
 V=sg+\lambda\sqrt s\,\|g\| B,
$$
where $B$ is uniform on the unit sphere in $g^\perp$. The following estimates use only unconditional rotational symmetry about $g$,
$$
 \mathbb E H(v)^j\le\mathbb E H(V)^j+o(s^5)\quad(j=1,2),\qquad
 \mathbb E H(V)\le C\big[\mathbb E H(U)+s\|q\|^2\big]+o(s^2). \tag{4}
$$
For the first, $\|W\|\le\lambda\sqrt s\|g\|$ except with probability $O(e^{-ck})$, since $\|y\|^2=(1+bs)^2\|Pg\|^2+\tau^2s$. Conditional on its length the direction of $W$ is uniform in $g^\perp$. The spherical average of any convex function at fixed center is nondecreasing in the radius, by evenness and convexity. Apply this to $H,H^2$.

For the second, $Tg$ has the law of $tg+\sqrt{t(1-t)}\|g\|B$, where $t$ is independent of $B$ with beta parameters $k/2,(d-k)/2$. On $|t/s-1|\le\epsilon$ for sufficiently small fixed $\epsilon$ and large $d$, its transverse radius is at least that of $V$. Use radial monotonicity at center $tg$, then the Lipschitz bound for $\sqrt H$ to change the axial coordinate. This gives
$$
 \Pr(|t/s-1|\le\epsilon)\,\mathbb E H(V)
 \le 2\mathbb E H(Tg)+\ell\,\mathbb E(t-s)^2 .
$$
Here $\mathbb E(t-s)^2=O(s^2/k)$, and $\mathbb E H(Tg)\le2\mathbb E H(U)+\ell s\|q\|^2$. This proves (4). No claim about a uniform direction conditional on the full pilot or on $a$ is needed.

We will also use
$$
 v-y=\tfrac12 s g+o_{L^4}(s),\qquad
 q^\top y=\tfrac12s q^\top g+o_{L^2}(s\|q\|). \tag{5}
$$
For the first statement, $\widehat g^\top P\widehat g$ has beta parameters $m/2,(d-m)/2$, mean $m/d$ and fourth central moment $O(s^4/k^2)$ by the beta moment formula. Also $\mathbb E(\widehat g^\top a)^4=3/[d(d+2)]$. For the second, apply polarization to $q^\top Pg$ using unit vectors, and $\mathbb E(q^\top a)^2=\|q\|^2/d$. If $q=0$ the second identity is exact.

## 4. Why the relevant scale is $s^2$ for the unknown value correction

Let $A=s^2+\mathbb E H(U)$. The tangent at zero and $\|q\|^2\le2\ell H(0)$ give
$$
 H(0)\le \mathbb E H(U)+s q^\top u,\qquad H(0)+\|q\|^2=O(A).
$$
By (4), (5) and the Lipschitz bound for $\sqrt H$,
$$
 \mathbb E H(y)+\mathbb E\|R(y)\|^2+\mathbb E D(y)=O(A).
$$
The squared errors of the $P$ and $Q$ parts of (1) have sum $O(s A)$, by $\mathbb E P=(m/d)I$ and conditional averaging of the fresh $Q$. On $|u^\top a|\le L$, clipping bounds the squared coordinate error by
$$
 2L\left(|q^\top a|+\frac{D(y)+Ms^2/2}{\tau\sqrt s}\right).
$$
The complement contributes $o(s^3)$ by the sphere tail. Since $L=o(\sqrt s)$ and $\mathbb E|q^\top a|\le\|q\|/\sqrt d=O(\sqrt{A/d})$, the expectation is $o(A)$, using $A\ge s^2$ and $k/\log d\to\infty$. Therefore $E_X=o(A)$. Equation (3) implies $2\mathbb E H(X)\le E_X$, so
$$
 \mathbb E H(U)\le2\mathbb E H(X)+\ell E_X=o(A).
$$
It follows that $A\sim s^2$, $\|q\|=O(s)$, and $\mathbb E H(V)=o(s^2)$ by (4).

We need one more moment to estimate the recovered coordinate. The Poincaré inequality on the sphere of radius $\lambda\sqrt s\|g\|$ in $d-1$ dimensions gives
$$
 \operatorname{Var}H(V)\le
 \frac{\lambda^2s\|g\|^2}{d-2}\,2\ell\mathbb E H(V)=o(s^4),
$$
since $s/d=s^2/k$. By (4), $H(v)=o_{L^2}(s^2)$, hence $R(v)=o_{L^4}(s)$. Also $R(y)=O_{L^4}(s)$ by (5).

## 5. Bounds on the three coordinate errors

First, apply (2) with $x=0,v=U$ and take expectations. Since $R(U)=o_{L^2}(s)$ and $H(0)\ge\|q\|^2/(2\ell)$,
$$
 \|q\|^2\le \ell s q^\top u+o(s^2),\qquad
 \|q-bs u\|^2\le b^2s^2+o(s^2).
$$
Second, apply (2) with $x=y$ and $v$ from Section 3. Using $H(y)\ge\|R(y)\|^2/(2\ell)$, (5), $g=u+O(s)$ and the moment bounds gives
$$
 \mathbb E\|R(y)\|^2\le \tfrac12\ell s\mathbb E[R(y)^\top u]+o(s^2),\qquad
 \mathbb E\|R(y)-bs u/2\|^2\le b^2s^2/4+o(s^2).
$$
Consequently the pilot and last projected errors contribute at most $b^2 s^3/2+o(s^3)$ and $b^2s^3/8+o(s^3)$, respectively. In the last estimate, $Q$ is fresh given $P,a$ and its conditional rank fraction is $(1/2+o(1))s$.

Finally smoothness from $v$ to $y$ and (5) give
$$
 H(y)\le \ell s^2/8+o_{L^2}(s^2),\qquad
 q^\top y-H(0)\le \tfrac12s q^\top u-\frac{\|q\|^2}{2\ell}+o_{L^2}(s^2)
 \le \ell s^2/8+o_{L^2}(s^2).
$$
Thus $0\le D(y)\le Ms^2+o_{L^2}(s^2)$. Subtracting the midpoint in (1) has mean square cost at most $M^2s^3/(4\tau^2)+o(s^3)$ on the recovered coordinate. Here $\mathbb E(q^\top a)^2=O(s^2/d)=o(s^3)$ and clipping can increase the error only on the negligible tail $|u^\top a|>L$.

Dropping the nonpositive term in (3), the full gap has excess coefficient at most
$$
 2\left[\tfrac58 b^2+\frac{M^2}{4\tau^2}\right].
$$
Let $\tau^2$ increase to $1/2$ after the dimension limit. This gives $27/128$ as claimed. The argument uses exact readings throughout. It does not control an unknown perturbation of the anchor value.

## 6. Moving the queries farther when separate batches are affordable

Assume now $k^3/d^2\to\infty$ in addition to $s=k/d\to0$. For exact reports, or even causal errors bounded by $c_d/\sqrt d$ with $c_d=o(s^2)$, the adaptive value satisfies
$$
 \boxed{\limsup\frac{V_{\rm adaptive}-2(1-s)}{s^3}\le \frac3{64}.}
$$
The same radial comparison permits a query farther along the current estimate. After an $\alpha$ fraction of the calls, the estimate has length about $\sqrt{\alpha s}$ on difficult objectives. Extending its length nearly to $\sqrt s$ raises the axial component from about $\alpha s$ to about $\sqrt\alpha\, s$.

### Rule and cost

Fix $n\ge2$ and $0<\epsilon<1$. Use $n$ batches of sizes $b_j$ as equal as possible. Write $z_0=0$ and for $j=1,\ldots,n$ let
$$
 \alpha_j=(j-1)/n,\qquad \theta_j=(1-\epsilon)\sqrt{\alpha_j},\qquad
 y_1=0,\qquad
 y_j=\Pi_{1/2}\left(\frac{1-\epsilon}{\sqrt{\alpha_j}}z_{j-1}\right)\quad(j>1),
$$
where $\Pi_r$ projects onto the ball of radius $r$. Draw $b_j$ fresh Haar orthonormal columns $a_i$ in the complement of the previously measured subspaces. Query the $b_j$ sites $y_j+\eta a_i$ at radius $\eta=\sqrt{c_d}+s^2$. With reports $Y_i$ and their mean $\overline Y$, set
$$
 G_j=-\frac1{4\eta}\sum_i(Y_i-\overline Y)a_i,\qquad
 z_j=z_{j-1}+[1+b(1-\theta_j)s]G_j .
$$
Return $X=\Pi_1(z_n)$. The sites are legal for large $d$. Remove the centered span (coefficient sum zero) with projector $Q_j$ of rank $r_j=b_j-1$ before the next draw. Write $T_j=\sum_{i\le j}Q_i$, $T_0=0$. Each $T_j$ is marginally a Haar projector and $y_j\in\operatorname{ran}T_{j-1}$. Total rank is $k-n$, losing $n/d=o(s^3)$ in measured fraction.

The [centered estimate](bounds.md) applied conditionally in the fresh space gives
$$
 G_j=Q_j(u-R(y_j))+e_j,\qquad
 \mathbb E\|e_j\|^2=O\big(s[\eta^2+c_d^2/\eta^2]\big)=o(s^3). \tag{6}
$$
Indeed the dimension of that space is $d-O(k)$, the centered Taylor remainder has squared norm in expectation $O(s\eta^2)$ after division by the radius, and the errors have squared norm at most $b_j c_d^2/(16d\eta^2)$ after division by $4\eta$. This needs no independence among the reports. Fresh columns remain private until their batch is generated. Causal errors therefore preserve the conditional Haar law used at subsequent steps.

### Induction on the measured subspaces

Let $U=T_nu$. Equation (3) holds with $1-s$ replaced by $1-s+n/d$. Consider sequences with expected half gap at least $1-s$. The conditional rank fractions are $(1/n+o(1))s$. Since $y_j$ are capped, (6) gives $\mathbb E\|X\|^2=O(s)$, hence $E_X=O(s)$ and $\|u\|\to1$. As before $A=s^2+\mathbb E H(U)$ satisfies $H(0)+\|q\|^2=O(A)$.

For $j>1$ use the proxy
$$
 Y_j^*=\frac{1-\epsilon}{\sqrt{\alpha_j}}T_{j-1}u,\qquad
 v_j=su+Y_j^*-(\widehat u^\top Y_j^*)\widehat u,\qquad \widehat u=u/\|u\|.
$$
The comparison in Section 3 now uses $u$ as axis and $1-\epsilon<\lambda<1$. The proxy has transverse radius at most $\lambda\sqrt{s}\|u\|$ except with probability $O(e^{-ck})$ by the beta projection tail. The final fraction $(k-n)/d$ differs from $s$ by $o(s)$, so the same proof, using $\mathbb E(t-s)^2=o(s^2)$ for the rank $k-n$ beta variable, gives
$$
 \mathbb E H(v_j)\le C\mathbb E H(U)+o(s^2),\qquad
 v_j-Y_j^*=(1-\theta_j)s u+o_{L^2}(s). \tag{7}
$$
Consequently $\mathbb E H(Y_j^*)=O(A)$. The proxy exceeds radius $1/2$ with probability $O(e^{-ck})$ and has bounded norm for fixed $n$.

Inductively,
$$
 \mathbb E\|z_j-T_ju\|^2=O(s A). \tag{8}
$$
For the first batch use $R(0)=q$. At each later batch, (8) for $j-1$ and nonexpansiveness of the anchor cap give $\mathbb E\|y_j-Y_j^*\|^2=O(sA)$, hence $\mathbb E H(y_j)=O(A)$ and $\mathbb E\|R(y_j)\|^2=O(A)$. Conditional averaging of $Q_j$ and (6) bound the new squared error by $O(sA)$. Orthogonality adds this to the previous error, proving (8). All constants here may depend on fixed $n,\epsilon$.

Projection of $z_n$ cannot increase its distance to $U$. Thus $E_X=O(sA)$ and by (3) with the rank adjustment, $2\mathbb E H(X)\le E_X+n/d$. Lipschitz continuity of $\sqrt H$ gives $\mathbb E H(U)=O(sA)+o(s^3)=o(s^2)$. Now (7) yields $\mathbb E H(v_j)=o(s^2)$, and $v_j-y_j=(1-\theta_j)s u+o_{L^2}(s)$ by (8).

### The limiting coefficient

Apply (2) from $y_j$ to $v_j$ as in Section 5. For $j=1$ use $U$ in place of $v_j$ and $\mathbb E U=(s-n/d)u$ since $R(0)$ is deterministic. This gives
$$
 \mathbb E\|R(y_j)-b(1-\theta_j)s u\|^2
 \le b^2(1-\theta_j)^2s^2+o(s^2).
$$
Each projected update therefore contributes at most $b^2(1-\theta_j)^2 s^3/n+o(s^3)$ in mean square, including (6) by Cauchy–Schwarz. Use orthogonality, nonexpansiveness of the output projection, and (3) with the rank adjustment. The excess coefficient in the full gap is at most
$$
 \frac{2b^2}{n}\sum_{j=1}^n(1-\theta_j)^2.
$$
Taking $n\to\infty$ and then $\epsilon\downarrow0$ after the dimension limit gives $2b^2\int_0^1(1-\sqrt t)^2\,dt=3/64$. The argument only uses fixed $n$ in the dimension limit.

## 7. Recovering both batch means with small causal errors

Return to $s\to0$, $k/\log d\to\infty$, without the condition on $k^3/d^2$. If $c_d=o(s^2)$, two private batches still improve strictly on every single batch,
$$
 \boxed{\limsup\frac{V_{\rm two}-2(1-s)}{s^3}\le\frac{27}{100}<\frac9{32}.}
$$
The single-batch lower bound uses exact reports, which the adversary can still supply. A pair of shifted regular simplices replaces the forward differences. In each simplex the differences recover a gradient projection while the mean estimates one additional coordinate. In particular, no exact value at zero is assumed here.

### Algorithm

Use the constants and scales
$$
 \alpha=3/10,\quad \theta=2/5,\quad \tau^2=9/20,\quad
 M_2=b[\theta^2+(1-\theta)^2],\quad
 \rho=\sqrt{c_d}+s^2=o(s),\quad \delta=c_d/\sqrt d.
$$
Take $\tau>0$. Split the $k$ calls into groups of sizes $m=\lfloor\alpha k\rfloor$ and $k-m$. A simplex of size $p$ has unit vertices $v_i$ summing to zero in a Haar-random orientation of a fixed simplex in a uniformly random $(p-1)$-dimensional subspace of the specified ambient space, with projector $J$. Thus $\sum_i v_i v_i^\top=pJ/(p-1)$. At center $w$ use sites $w+\rho v_i$, with reports of mean $\overline Y$. Define
$$
 G_w=-\frac{p-1}{4p\rho}\sum_i Y_i v_i,\qquad
 B_w=\frac{2(\|w\|^2+\rho^2)-\overline Y+Y_0}{4}.
$$
Here $Y_0=0$ is the initial report. Write $C$ for clipping to $[-L,L]$ as in Section 1.

1. Take a uniform unit vector $h$. Use the first simplex in $h^\perp$ at $w=sh$, and denote its projector by $P$. Compute
$$
 G=\Pi_{2\sqrt s}G_{sh},\qquad
 x_h=C\left(\frac{B_{sh}-b s^{5/2}/2}{s}\right).
$$
2. Draw a fresh uniform direction $a$ orthogonal to $h$ and $P$. Use the second simplex in the remaining space perpendicular to $h,P,a$, with projector $Q$, at
$$
 y=(\theta/\alpha)G+\tau\sqrt s\,a,\qquad
 x_a=C\left(\frac{B_y-(\theta/\alpha)\|G\|^2-M_2s^2/2}{\tau\sqrt s}\right).
$$
3. Return the projection to the unit ball of
$$
 (1+bs)G+x_h h+x_a a+[1+b(1-\theta)s]G_y.
$$
All queries are in the ball for large $d$ by the cap on $G$. All $k$ directions count since $T=P+hh^\top+aa^\top+Q$ is a Haar projector of rank $k$.

### Estimates before identifying difficult objectives

In both batches, conditionally on the past and center, the centered estimate satisfies
$$
 G_w=J(u-R(w))+e,\qquad \mathbb E\|e\|^2=o(s^3). \tag{9}
$$
Indeed $Jw=0$. Each vertex individually is uniform on the unit sphere of the ambient space of dimension $d-O(k)$. The directional Taylor remainder has Lipschitz constant at most $4\rho^2$ on that sphere, so its variance is $O(\rho^4/d)$ by spherical Poincaré. The common expectation cancels in the simplex sum. The synthesis matrix with columns $v_i$ has squared operator norm $p/(p-1)$. This gives mean square error $O(s[\rho^2+c_d^2/\rho^2])=o(s^3)$, including arbitrary bounded site errors. No independence among the vertices or errors is used.

By Lipschitz continuity of $R$, $\|R(sh)-q\|=O(s)$. Conditional averaging of $P$ given $h$ and (9) therefore give
$$
 \mathbb E\|G-Pg\|^2=O(s^3). \tag{10}
$$
The cap only costs an exponentially small tail since $\|Pg\|>2\sqrt s$ has probability $O(e^{-ck})$. For the two means we have
$$
 B_{sh}=s g^\top h+\overline D_1+O(\delta),\quad
 \overline D_1=m^{-1}\sum_i D(sh+\rho v_i),\qquad
 B_y=g^\top y+D(y)+O(\rho^2+\delta). \tag{11}
$$
The first equality uses the exact quadratic decomposition. The second uses smoothness to average around $y$. The discrepancy in using $(\theta/\alpha)\|G\|^2$ for $(\theta/\alpha)g^\top G$ is bounded by $(\theta/\alpha)2\sqrt s\|G-Pg\|=O_{L^2}(s^2)$ by (10).

Use the projected output $X$ in (3), $U=Tu$ and again restrict to sequences with expected half gap at least $1-s$. Equations (9), (10) and clipping give $\mathbb E\|X\|^2=O(s)$, hence $\|u\|,\|g\|\to1$. With $A=s^2+\mathbb E H(U)$ we have $H(0)+\|q\|^2=O(A)$.

### Two radial comparisons

For the second batch use the proxy $y^*=(\theta/\alpha)Pg+\tau\sqrt s\,a$. The inequality
$$
 \theta^2/\alpha+\tau^2=59/60<1
$$
allows exactly the comparison (4) with $W$ formed from $y^*$. The analogues of (5) hold with $1/2$ replaced by $1-\theta$ in the first and $\theta$ in the second. As $\mathbb E\|y-y^*\|^2=O(s^3)$ by (10), this proves $\mathbb E H(y)+\mathbb E D(y)=O(A)$.

For the first batch let $x$ be $sh$ or any individual $sh+\rho v_i$. Its direction is marginally uniform and its deterministic length is $(1+o(1))s$. Fix $0<\lambda<1$ and put $x'=\lambda\sqrt{s}\,x/\|x\|$. Compare $x'$ to $v'=sg+x'-(\widehat g^\top x')\widehat g$ as in (4), using any intermediate radius factor strictly between $\lambda$ and 1. We obtain $\mathbb E H(v')=O(A)$ and $v'-x'=sg+o_{L^4}(s)$ by spherical moments. Thus $\mathbb E D(x')=O(A)$, using $\mathbb E q^\top x'=0$. Convexity of $D$ and $D(0)=0$ give
$$
 0\le D(x)\le\frac{\|x\|}{\lambda\sqrt s}D(x'),\qquad
 \mathbb E D(x)=O(\sqrt s A). \tag{12}
$$
This extra factor $\sqrt s$ is what permits the first batch to use a common shift of length $s$.

The squared errors on $P,Q$ total $O(sA)$ by (9), (10) and the bound on $\mathbb E H(y)$. From (11), (12) and $\mathbb E|q^\top h|,\mathbb E|q^\top a|\le\|q\|/\sqrt d$, the two unclipped coordinate estimates have expected absolute errors relative to $u^\top h,u^\top a$ of order
$$
 O\big(\sqrt{A/d}+A/\sqrt{s}\big).
$$
Here $\delta/s=o(s^{3/2})$ and $\rho^2=o(s^2)$. As in Section 4, multiplying by $2L$ and adding the negligible clipping tails bounds the two squared errors by $o(A)$. The final projection cannot increase distance to $U$. This proves $E_X=o(A)$ and hence $\mathbb E H(U)=o(s^2)$, $A\sim s^2$.

### Sharp estimates for the two means

Now (12) gives $\mathbb E D(sh)=O(s^{5/2})$. By (2), $\|R(sh)-q\|^2\le 2\ell D(sh)$. Conditional averaging in (9) improves (10) to
$$
 \mathbb E\|G-Pg\|^2=o(s^3).
$$
In particular the discrepancy after (11) is $o_{L^2}(s^2)$. Also $y-y^*=o_{L^4}(s)$, since the difference is bounded by a constant times $\sqrt s$ except on the exponentially small tail of $\|Pg\|$.

The second batch can therefore use Section 5 directly. The comparison point $v$ formed from $y^*$ has $H(v)=o_{L^2}(s^2)$ and $v-y=(1-\theta)s u+o_{L^4}(s)$. Consequently
$$
 0\le D(y)\le M_2s^2+o_{L^2}(s^2),\qquad
 \mathbb E\|R(y)-b(1-\theta)s u\|^2\le b^2(1-\theta)^2s^2+o(s^2).
$$
For the first batch, $H(v')=o_{L^2}(s^2)$ by (4) and spherical Poincaré as in Section 4. Smoothness then gives $H(x')\le b s^2+o_{L^2}(s^2)$, since $v'-x'=s u+o_{L^4}(s)$. Also $q^\top x'=o_{L^2}(s^2)$ by the sphere moment and $\|q\|=O(s)$. Equation (12) yields
$$
 0\le\overline D_1\le (b/\lambda)s^{5/2}+o_{L^2}(s^{5/2}).
$$
This holds for every fixed $\lambda<1$, so the limiting upper coefficient is at most $b$. The common initial error is included in (11).

Subtracting the two midpoints and using (11), the limiting contributions of $h,a$ to $E_X/s^3$ are bounded by $b^2/4$ and $M_2^2/(4\tau^2)$. The pilot and final projected contributions are at most $\alpha b^2$ and $(1-\alpha)b^2(1-\theta)^2$, by (9), the improved (10) and the two ball inequalities from Section 5. Applying (3), the full gap coefficient is at most
$$
 2b^2\left[\alpha+(1-\alpha)(1-\theta)^2+\frac14+
 \frac{[\theta^2+(1-\theta)^2]^2}{4\tau^2}\right]
 =\frac{857}{3200}<\frac{27}{100}.
$$
