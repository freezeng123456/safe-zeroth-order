# Two private batches below the cubic noise scale

[Model](README.md#1-exactly-what-the-algorithm-knows) · [Earlier two-batch rule](rank.md#7-recovering-both-batch-means-with-small-causal-errors) · [Single-batch lower bound](few.md#1-the-lower-bound-for-a-single-batch)

Suppose $s=k/d\to0$, $k/\log d\to\infty$ and $c=o(s^{3/2})$. For the full smooth class with causal errors bounded by $c/\sqrt d$, including the initial report, we have
$$
 \boxed{\limsup \frac{V_{\rm two}-2(1-s)}{s^3}
 \le \frac{79}{400}<\frac9{32}
 =\lim \frac{V_{\rm batch}-2(1-s)}{s^3}.}
$$
Here $V_{\rm two}$ allows at most two rounds, with all sites in each round fixed before its first answer. The single-batch lower bound follows by using exact replies in the [single-batch obstruction](few.md). Section 4 proves the matching upper bound with errors. Both algorithms use all $k$ coordinates. Two observations make this possible. A local tangent remainder on a short probe is controlled by the remainder on a longer probe in the same direction. Also, the first simplex mean can be biased only to the extent that its centered estimate beats the worst projection error.

## 1. Sites and estimates

Use $\ell=3/4$, $b=\ell/2$, and set
$$
 \alpha=3/10,\qquad \theta=2/5,\qquad \sigma=\sqrt{9/20},
 \qquad M=b[\theta^2+(1-\theta)^2].
$$
Choose positive $\tau,\lambda$ with $\tau\to0$, $\lambda=o(\tau)$ and $c/s^{3/2}=o(\lambda)$. For instance take $\tau=(c/s^{3/2}+1/k)^{1/3}$ and $\lambda=\tau^2$. Put $t=\tau\sqrt s$, $\rho=\lambda\sqrt s$, $L=\sqrt{40\log d/d}$. Write $C$ for clipping to $[-L,L]$ and $\Pi_r$ for Euclidean projection onto the ball of radius $r$.

For a group of size $p$ at center $w$ take unit vertices $v_i$ of a randomly oriented regular simplex centered at zero in the indicated fresh space. Its span projector $J_w$ has rank $p-1$, and $\sum_i v_iv_i^\top=pJ_w/(p-1)$. Query $w+\rho v_i$ and form
$$
 G_w=-\frac{p-1}{4p\rho}\sum_i Y_i v_i,\qquad
 B_w=\frac{2(\|w\|^2+\rho^2)-\overline Y+Y_0}{4}.
$$

1. Draw a uniform unit vector $h$. Use $m=\lfloor\alpha k\rfloor$ sites centered at $th$ in $h^\perp$. Set $P=J_{th}$,
$$
 G=\Pi_{2\sqrt s}G_{th},\qquad x_h=C(B_{th}/t).
$$
2. Draw a fresh uniform unit vector $a$ perpendicular to $h,P$. Use $k-m$ sites in the space perpendicular to $h,P,a$, centered at
$$
 y=(\theta/\alpha)G+\sigma\sqrt s\,a,\qquad Q=J_y .
$$
Set
$$
 x_a=C\left(\frac{B_y-(\theta/\alpha)\|G\|^2-Ms^2/2}{\sigma\sqrt s}\right).
$$
3. Return
$$
 X=\Pi_1\big((1+bs)G+x_h h+x_a a+[1+b(1-\theta)s]G_y\big).
$$

The cap on $G$ keeps every site in the unit ball for large $d$. The projector $T=P+hh^\top+aa^\top+Q$ is Haar of rank $k$. Causality leaves the next draw uniform conditionally on the past. The bounds on the additive reading errors within each batch hold pathwise.

## 2. Radial and local estimates

For the minimizer $u$ write
$$
 H(x)=\frac{2\|x-u\|^2-f(x)+f(u)}4,\quad R(x)=-\nabla H(x),
 \quad q=R(0),\quad g=u-q,\quad D(x)=H(x)-H(0)+q^\top x .
$$
As in [the anchor argument](rank.md#2-the-correction-to-a-quadratic), $H$ is convex, nonnegative and $\ell$-smooth, $\sqrt H$ is $\sqrt b$-Lipschitz, $\|R(x)\|^2\le2\ell H(x)$ and
$$
 H(v)\ge H(x)-R(x)^\top(v-x)+\frac{\|R(v)-R(x)\|^2}{2\ell}. \tag{1}
$$
Let $U=Tu$, $A=s^2+\mathbb E H(U)$, $E_X=\mathbb E\|X-U\|^2$. Then
$$
 \tfrac12\mathbb E[f(X)-f(u)]=(1-s)\|u\|^2+E_X-2\mathbb E H(X). \tag{2}
$$
By the tangent at zero, $H(0)\le\mathbb E H(U)+s q^\top u$, whence $H(0)+\|q\|^2=O(A)$.

Here is the centered estimate we will use. Put
$$
 D_w(x)=H(x)-H(w)+R(w)^\top(x-w).
$$
If $v$ is one marginal simplex vertex and for a fixed $\gamma>0$,
$\mathbb E H(w+\gamma\sqrt s\,v)=O(A)$, then
$$
 G_w=J_w(u-R(w))+e_w,\qquad
 \mathbb E\|e_w\|^2=O(s\lambda A+c^2/\lambda^2)=o(sA). \tag{3}
$$
Indeed, condition on the past and center before drawing the entire simplex orientation. The new space has dimension $N=d-O(k)$ and is orthogonal to $w$. After subtracting the affine part from the clean readings the residual is the simplex synthesis of $D_w(w+\rho v_i)$ divided by $\rho$, with multiplier $(p-1)/p$. Subtract its common conditional scalar mean before synthesis. Spherical Poincaré bounds each conditional variance by
$$
 \frac{\rho^2}{N-1}\mathbb E[\|R(w+\rho v)-R(w)\|^2\mid\text{past},w]
 \le\frac{2\ell\rho^2}{N-1}\mathbb E[D_w(w+\rho v)\mid\text{past},w]
$$
by (1). Convexity along the ray and the conditional mean-zero direction give
$$
 \mathbb E D_w(w+\rho v)\le(\lambda/\gamma)\mathbb E D_w(w+\gamma\sqrt s\,v)
 \le(\lambda/\gamma)\mathbb E H(w+\gamma\sqrt s\,v).
$$
The synthesis matrix has squared operator norm $p/(p-1)$. The clean mean square error is thus $O(s\lambda A)$ and the site error contributes at most $(p-1)c^2/(16d\rho^2)$. This proves (3). Even without the hypothesis on the longer probe, $D_w(w+\rho v)\le b\rho^2$ gives the crude bound $O(s\rho^2+c^2/\lambda^2)$.

It suffices to bound sequences with expected half gap at least $1-s$. The crude bound, bounded gradients at capped centers, fresh projected ranks of order $s$ as fractions of ambient dimension, and $L^2=o(s)$ give $\mathbb E\|X\|^2=O(s)$ and $E_X=O(s)$. Thus $\|u\|\to1$ by (2).

We record a radial comparison about $\widehat u=u/\|u\|$. For a bounded random point $z$ invariant in law under rotations fixing $u$, let
$$
 v_z=su+z-(\widehat u^\top z)\widehat u.
$$
Suppose its transverse norm is below $\xi\sqrt s\,\|u\|$ for some fixed $\xi<1$ except on events of probability $O(e^{-\Omega(k)})$. Then
$$
 \mathbb E H(v_z)\le O(\mathbb E H(U))+o(s^2).
 \tag{4}
$$
When $\mathbb E H(U)=o(s^2)$ this strengthens to $H(v_z)=o_{L^2}(s^2)$. Indeed the spherical averages of $H,H^2$ at center $su$ increase weakly in the transverse radius by convexity and symmetry. It suffices to use $V=su+\xi\sqrt s\|u\| B$ with $B$ uniform on the unit sphere of $u^\perp$. Write $U$ in law as $Zu+\sqrt{Z(1-Z)}\|u\|B$ with an independent beta fraction $Z$ of parameters $k/2,(d-k)/2$, mean $s$ and variance $O(s^2/k)$. On $|Z/s-1|\le\epsilon$ for sufficiently small fixed $\epsilon$, the transverse radius dominates that of $V$. Radial monotonicity at $Zu$ followed by the Lipschitz inequality for $\sqrt H$ gives
$$
 \Pr(|Z/s-1|\le\epsilon)\,\mathbb E H(V)
 \le 2\mathbb E H(U)+\ell\mathbb E(Z-s)^2.
$$
The probability tends to one. Spherical Poincaré gives $\operatorname{Var}H(V)\le 2\ell s\,\mathbb E H(V)/(d-2)$, proving the stronger assertion. The exceptional probabilities are smaller than every fixed power of $s$ by $k/\log d\to\infty$.

## 3. Reduction to small correction at the final projection

For any uniform direction $n$ and any fixed $0<r<1$, (4) at $z=r\sqrt s\,n$ gives $\mathbb E H(z)=O(A)$ since $v_z-z=su+o_{L^4}(s)$ by spherical moments. Thus $\mathbb E D(z)=O(A)$. Convexity and $D(0)=0$ imply
$$
 \mathbb E D(th)=O(\tau A),\qquad
 \mathbb E D(th+\rho v_i)=O(\tau A). \tag{5}
$$
Each point has a marginally uniform direction and radius at most $(1+o(1))t$. Likewise $th+\gamma\sqrt s\,v_i$ has uniform direction with radius below $r\sqrt s$ for fixed $0<\gamma<r$ and large $d$. Radial monotonicity verifies the hypothesis of (3). By (1), $\mathbb E\|R(th)-q\|^2\le2\ell\mathbb E D(th)$. Projecting conditionally on $h$ and using (3) gives
$$
 \mathbb E\|G-Pg\|^2=o(sA),\qquad
 \mathbb E\|G-Pu\|^2=O(sA). \tag{6}
$$
The cap costs only an exponentially small tail because $\|g\|\le1$ and $\|Pg\|\le2\sqrt s$ except with probability $O(e^{-\Omega(k)})$.

For the second batch compare $y+r\sqrt s\,v_i$ to
$$
 z=(\theta/\alpha)Pu+\sigma\sqrt s\,a+r\sqrt s\,v_i
$$
with $r=0,\lambda$ or a fixed sufficiently small $\gamma>0$. Its law is invariant under rotations fixing $u$, regardless of the errors in $G$. Since $\theta^2/\alpha+\sigma^2=59/60<1$, choose $\gamma$ with $59/60+\gamma^2<1$. The beta projection tail for $\|Pu\|^2$ gives the radius condition in (4), and
$$
 v_z-z=(1-\theta)s u+o_{L^4}(s),\qquad
 q^\top z=\theta s q^\top u+o_{L^2}(s\|q\|). \tag{7}
$$
These follow from the fourth central moment $O(s^4/k^2)$ of the rank-$(m-1)$ beta fraction, polarization for $q^\top Pu$ and spherical moments of $a,v_i$. By (4), (6) and the Lipschitz bound for $\sqrt H$,
$\mathbb E H(y+r\sqrt s\,v_i)=O(A)$ for these radii. This verifies (3) for the second batch, and gives $\mathbb E D(y+\rho v_i)=O(A)$ by (6), (7) and $\|q\|=O(\sqrt A)$.

The two centered parts of the output now have total squared error $O(sA)$ in expectation by (6), (3) and fresh projection of $R(y)$. For the means the exact decomposition is
$$
 B_w=g^\top w+\overline D_w^{\,0}+O(c/\sqrt d),\qquad
 \overline D_w^{\,0}=p^{-1}\sum_i D(w+\rho v_i).
 \tag{8}
$$
Replacing $g^\top G$ with $\|G\|^2$ costs at most $2\sqrt s\|G-Pg\|=o_{L^2}(s\sqrt A)$ by (6). Equations (5), (8) and the second-batch bound give expected absolute errors before clipping, relative to $u^\top h,u^\top a$, of order
$$
 O\left(\sqrt{A/d}+A/\sqrt s\right).
$$
Here $c/(\sqrt d\,t)=o(s^{3/2})$ since $c/s^{3/2}=o(\tau)$ and $k\to\infty$. On the event that the target coordinate lies in $[-L,L]$, the clipped squared error is bounded by $2L$ times the absolute unclipped error. The two exceptional tails contribute $o(s^3)$ by the spherical coordinate bound. Thus both expected squared errors are $o(A)$ since $A\ge s^2$ and $L=o(\sqrt s)$. The final projection cannot increase distance to $U$.

We have $E_X=o(A)$. Equation (2) gives $2\mathbb E H(X)\le E_X$, hence $\mathbb E H(U)\le 2\mathbb E H(X)+\ell E_X=o(A)$. Thus
$$
 A\sim s^2,\qquad \mathbb E H(U)=o(s^2),\qquad \|q\|=O(s). \tag{9}
$$

## 4. The first mean uses the slack of the first projection

Set $J=\|q/s-bu\|^2$. Apply (1) at $x=0,v=U$, take expectations and use $\mathbb E U=su$, $H(0)\ge\|q\|^2/(2\ell)$ and $R(U)=o_{L^2}(s)$ from (9). We obtain
$$
 \|q\|^2\le\ell s q^\top u+o(s^2),\qquad J\le b^2+o(1).
$$
By (6) the pilot projection error satisfies
$$
 \mathbb E\|(1+bs)G-Pu\|^2=\alpha J s^3+o(s^3). \tag{10}
$$

Fix $0<r<1$. Let $x=th+\rho v_i$ be one marginal pilot site, $n=x/\|x\|$, $z=r\sqrt s\,n$, $v=v_z$, and $a_0=\|x\|/(r\sqrt s)=(1+o(1))\tau/r$. By (4), (9),
$$
 H(v)=o_{L^2}(s^2),\qquad v-z=su+o_{L^4}(s).
$$
Thus $H(z)=O_{L^2}(s^2)$, and $D(z)=O_{L^2}(s^2)$ since $\|q^\top z\|_{L^2}=O(s^2/\sqrt k)$. Convexity gives $0\le D(x)\le a_0D(z)$. By (1) and the definition of $D$ it follows that
$$
 R(x)=q+o_{L^4}(s),\qquad H(x)=H(0)+o_{L^2}(s^2).
$$

For the sharper estimate apply (1) from $x$ to $v$. Since $v-x=(v-z)+(1-a_0)x/a_0$ and $H(x)-H(0)\le -R(x)^\top x$ by convexity,
$$
 \begin{split}
 D(x)
 &\le q^\top x+\frac{a_0}{1-a_0}
 \left[H(v)-H(x)+R(x)^\top(v-z)-\frac{\|R(v)-R(x)\|^2}{2\ell}\right]\\
 &\le a_0\left[sq^\top u-H(0)-\frac{\|q\|^2}{2\ell}\right]+o_{L^2}(a_0s^2)\\
 &\le a_0s^2\,\frac{b^2-J}{\ell}+o_{L^2}(a_0s^2).
 \end{split} \tag{11}
$$
The middle line uses $q^\top x=a_0q^\top z$ and $R(v)=o_{L^4}(s)$. The last uses $H(0)\ge\|q\|^2/(2\ell)$ and $\ell s q^\top u-\|q\|^2=s^2(b^2\|u\|^2-J)$. Inequalities with moment remainders bound the positive part of the excess in that norm.

Average (11) over the pilot sites and divide by $t$ in (8). The term $q^\top h$ has second moment $O(s^2/d)=o(s^3)$, and clipping costs at most the negligible tail as before. Since $D\ge0$ we get
$$
 \mathbb E(x_h-u^\top h)^2/s^3
 \le\frac{(b^2-J)_+^2}{r^2\ell^2}+o(1)
 \le\frac{(b^2-J)_+}{4r^2}+o(1).
$$
Choose any fixed $r<1$ sufficiently close to one that $1/(4r^2)<\alpha$. Combining with (10), the entire first batch contributes at most $(\alpha b^2+o(1))s^3$.

**Single-batch consequence.** Take $m=k$, $\alpha=1$ and return $\Pi_1((1+bs)G+x_hh)$. In (2) use $T=P+hh^\top$ of rank $k$. The first-batch estimates in Sections 2 and 3 prove (9) directly, since the pilot alone contributes $O(sA)+o(A)$ to $E_X$. The proof of (10) and (11) applies with $\alpha=1$. The full gap excess is at most $(2b^2+o(1))s^3$, giving the matching $9/32$.

## 5. The second batch

In (6) the first error is $o_{L^2}(s^{3/2})$. It is bounded by $4\sqrt s$ outside the negligible tail of $\|Pg\|$, and uniformly bounded everywhere. Consequently it is $o_{L^4}(s)$. Since $\|Pq\|=O_{L^4}(s^{3/2})$ by beta moments, we also have $G-Pu=o_{L^4}(s)$. For $x=y+r\sqrt s\,v_i$ with $r=0$ or $\lambda$, let $z$ be the corresponding proxy of Section 3. Equations (4), (7), (9) show that
$$
 H(v_z)=o_{L^2}(s^2),\quad v_z-x=(1-\theta)s u+o_{L^4}(s),\quad
 q^\top x=\theta s q^\top u+o_{L^2}(s^2).
$$
Smoothness from $v_z$ now gives $H(x)\le b(1-\theta)^2s^2+o_{L^2}(s^2)$. Completing the square,
$$
 q^\top x-H(0)\le\theta s q^\top u-\|q\|^2/(2\ell)+o_{L^2}(s^2)
 \le b\theta^2 s^2+o_{L^2}(s^2).
$$
Hence $0\le\overline D_y^{\,0}\le Ms^2+o_{L^2}(s^2)$. The replacement error after (8) is now $o_{L^2}(s^2)$, and $c/\sqrt d=o(s^2)$, $\mathbb E(q^\top a)^2=o(s^3)$. Subtracting the midpoint gives
$$
 \mathbb E(x_a-u^\top a)^2\le \frac{M^2}{4\sigma^2}s^3+o(s^3).
$$
Next use $x=y$ in (1) with $v=v_z$. The lower bound $H(y)\ge\|R(y)\|^2/(2\ell)$ and $R(v_z)=o_{L^4}(s)$ give
$$
 \mathbb E\|R(y)-b(1-\theta)s u\|^2
 \le b^2(1-\theta)^2s^2+o(s^2).
$$
The conditional rank fraction of $Q$ is $(1-\alpha+o(1))s$. Using (3) and $\mathbb E\|R(y)\|^2=O(s^2)$, the last projected squared error is therefore at most $(1-\alpha)b^2(1-\theta)^2s^3+o(s^3)$.

Add the four errors by orthogonality, use nonexpansiveness of the final projection, and discard the nonpositive term in (2). The full gap coefficient is at most
$$
 2b^2\left[\alpha+(1-\alpha)(1-\theta)^2+
 \frac{[\theta^2+(1-\theta)^2]^2}{4\sigma^2}\right]=\frac{79}{400}.
$$

## 6. When each batch can give up one coordinate

Under the same assumptions and the extra condition $k^3/d^2\to\infty$,
$$
 \boxed{\limsup\frac{V_{\rm adaptive}-2(1-s)}{s^3}\le\frac3{64}.}
$$
This extends [the extrapolated-anchor guarantee](rank.md#6-moving-the-queries-farther-when-separate-batches-are-affordable) to $c=o(s^{3/2})$. For a fixed number of batches only $o(s^3)$ is lost by using the centered parts alone.

Fix $n\ge2$ and $0<\epsilon<1$. Split the calls as evenly as possible into $n$ groups of sizes $p_j$. Write $z_0=0$, $T_0=0$, $\alpha_j=(j-1)/n$ and $\theta_j=(1-\epsilon)\sqrt{\alpha_j}$. For group $j$ take a simplex of radius $\rho$ as in Section 1, in the orthogonal complement of $T_{j-1}$, centered at
$$
 w_1=0,\qquad w_j=\Pi_{1/2}\left(\frac{1-\epsilon}{\sqrt{\alpha_j}}z_{j-1}\right)\quad(j>1).
$$
Set $T_j=T_{j-1}+J_{w_j}$ and
$$
 z_j=z_{j-1}+[1+b(1-\theta_j)s]G_{w_j},\qquad X=\Pi_1(z_n).
$$
Sites are legal for large $d$. Each $T_j$ is Haar of rank $\sum_{i\le j}(p_i-1)$, and $z_j$ belongs to its range. Let $U=T_nu$ and use $A,E_X$ from Section 2 with this $U$. Equation (2) and the tangent bound for $H(0)$ now use $s'=s-n/d$ in place of $s$ as the expected projection fraction. In particular $H(0)+\|q\|^2=O(A)$ still holds. The crude estimate after (3) and the bounded centers show $\mathbb E\|X\|^2=O(s)$, $E_X=O(s)$, so again $\|u\|\to1$ along sequences with half gap at least $1-s$. The proof of (4) is unchanged since the final beta fraction has $\mathbb E(Z-s)^2=O(s^2/k+n^2/d^2)=o(s^2)$.

We prove by induction that
$$
 \mathbb E\|z_j-T_ju\|^2=O(sA),\qquad \mathbb E\|e_{w_j}\|^2=o(sA). \tag{12}
$$
Use the proxy $w_1^*=0$ and $w_j^*=(1-\epsilon)T_{j-1}u/\sqrt{\alpha_j}$ for $j>1$. The induction hypothesis and nonexpansiveness of the cap give $\mathbb E\|w_j-w_j^*\|^2=O(sA)$, since exceeding the cap for the proxy has probability $O(e^{-\Omega(k)})$. For one fresh vertex $v$ and $r=0$ or fixed $\gamma>0$ with $(1-\epsilon)^2+\gamma^2<1$, the proxy point $z=w_j^*+r\sqrt s\,v$ satisfies the hypotheses of (4) by rotational invariance and beta concentration. Indeed its two terms are orthogonal, and for $j>1$ the squared length of the first term divided by $s\|u\|^2$ concentrates at $(1-\epsilon)^2$. Also
$$
 v_z-z=(1-\theta_j)s u+o_{L^2}(s)
$$
by the same beta and spherical moments as in (7), with the first group using $w_1^*=0$. Equations (4) and the Lipschitz bound for $\sqrt H$ give $\mathbb E H(w_j+r\sqrt s\,v)=O(A)$. Thus (3) proves the second estimate of (12). For the first, $R(w_j)$ has expected squared norm $O(A)$. Its projection onto the fresh $J_{w_j}$ costs $O(sA)$ in mean square. The rescaling of the projected $u$ costs $O(s^3)$, and the new error is orthogonal to all preceding ones. This proves (12) for each fixed $j$ including the initial group.

By (12), $E_X=O(sA)$, so the half-gap identity yields $2\mathbb E H(X)\le E_X+n/d$. Since $n/d=o(s^3)$, we obtain $\mathbb E H(U)=o(s^2)$ and $A\sim s^2$ as before. For $z=w_j^*$ it follows that
$$
 \mathbb E H(v_z)=o(s^2),\qquad v_z-w_j=(1-\theta_j)s u+o_{L^2}(s).
$$
Use (1) from $w_j$ to $v_z$, with $H(w_j)\ge\|R(w_j)\|^2/(2\ell)$ and Cauchy–Schwarz for the cross terms. This yields
$$
 \mathbb E\|R(w_j)-b(1-\theta_j)s u\|^2
 \le b^2(1-\theta_j)^2s^2+o(s^2).
$$
Each conditional projected rank fraction is $(1/n+o(1))s$. Therefore, using (12), the corresponding update has expected squared error at most $b^2(1-\theta_j)^2s^3/n+o(s^3)$. Add the errors by orthogonality and use the half-gap identity with $n/d=o(s^3)$. The full gap coefficient is at most
$$
 \frac{2b^2}{n}\sum_{j=1}^n[1-(1-\epsilon)\sqrt{(j-1)/n}]^2.
$$
Taking $n$ arbitrarily large and then $\epsilon$ arbitrarily small after the dimension limit gives $2b^2\int_0^1(1-\sqrt t)^2\,dt=3/64$.
