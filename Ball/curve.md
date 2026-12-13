# The leading gain throughout the feedback transition

[Model](README.md) · [Finite menus](menus.md) · [Opposite probes](codebook.md#4-opposite-probes-near-the-noise-threshold) · [Threshold](threshold.md)

Use $k=\lfloor d/2\rfloor$ and require $f(X)\le f(0)$ on every run. For each private tape, at most $2^B$ ordered lists of query sites may occur. The output may depend on the entire real-valued transcript. Let $G$ be 2 minus the minimax worst expected gap in this class. Write
$$
 t^2=2B\log(2)/d,\qquad \lambda_d=\delta/t^2,\qquad \delta=c/\sqrt d .
$$
Assume $\log d\ll B\ll d$, $c\to0$ and $\lambda_d\to\lambda\in(0,8/3)$. Then
$$
 \boxed{G/t^2\longrightarrow V(\lambda)=\alpha(4-2\alpha+R/\sqrt2).} \tag{1}
$$
To compute the constants set $K=2\lambda/3$. Starting at $b=\sqrt K$, increase $b$ with
$$
 h=K/b,\quad \alpha=b-h^2/b,\quad \gamma=b+h,\quad
 R=4-\alpha/2-3b/2-3K/\gamma,\quad
 D=4-4\alpha+(4-\alpha-3b)/\sqrt2 .
$$
Stop at the first zero of $\min(R,D)$. This is a one-dimensional monotone root calculation. The limit is $2+\sqrt2$ as $\lambda\downarrow0$ and zero as $\lambda\uparrow8/3$. By monotonicity of G in the error tolerance, $G=o(t^2)$ also at $\lambda_d\to8/3$. The smaller order at this boundary is not determined here.

The proof uses a fixed family of objectives with a radial Huber term perpendicular to the minimizer. A shift in its center spends the allowed error and saturates the bound from the opposite probes. Two compatible objectives then restrict both the validated move and any extra displacement based on the real transcript.

## 1. Scalar optimization and achievability

At $b=h=\sqrt K$ one has $\alpha=0$, $R=4-3\sqrt K>0$ and $D=4+R/\sqrt2$. Both R and D decrease strictly as b increases. Indeed $\alpha'=1+3h^2/b^2$, $\gamma'=1-h/b$ and $K/\gamma^2\le1/4$. At $\alpha=1$ one has $b>1$ and $D<0$. Thus the stated root is unique and $0<\alpha<1$. Continuity and the two endpoint limits follow from these formulas. At the lower endpoint $K\to0$, a root with $b\to0$ is impossible since $K/\gamma\le b$.

In the [two-probe bound (7)](codebook.md#4-opposite-probes-near-the-noise-threshold), the scale $s$ there satisfies $s\sim t^2$. Use its $\alpha,\gamma$ equal to the constants above. Since $2\gamma-\alpha=\gamma^2/b$ and $2\lambda=3K$, its certified margin equals R. If $R=0$, first take any slightly smaller positive $\alpha$ holding $\gamma$ fixed. The margin in that bound becomes strictly positive. Letting the smaller value tend to $\alpha$ after the dimension limit gives $\liminf G/t^2\ge V(\lambda)$.

To prepare the converse define the even Huber function and two scalar profiles
$$
 p_b(x)=\tfrac12 x^2-\tfrac12(|x|-b)_+^2,\qquad
 F(x)=x^2/2+3p_b(x),\qquad
 A(x)=4x-x^2/2-3p_b(x+h)+3h^2/2.
$$
The key identity is
$$
 \max_{A(x)\ge0} J(x)=V(\lambda),\qquad
 J(x)=4x-F(x)+A(x)/\sqrt2. \tag{2}
$$
In fact $\alpha<b$ and $\alpha+h>b$. Hence $F(\alpha)=2\alpha^2$ and
$$
 A(\alpha)=(4-3b)\alpha-\alpha^2/2+3(b-h)^2/2=\alpha R,
 \qquad J'(\alpha)=D.
$$
If $D=0$, strict concavity of J proves (2). Otherwise $R=0$, $D>0$, and $\alpha$ is the rightmost feasible point because A is strictly concave with $A(0)=A(\alpha)=0$. This also proves (2).

## 2. A fixed true objective and a causal report

Fix $0<\epsilon<1/100$ and set
$$
 T=(1+\epsilon)t,\qquad \theta=4\epsilon,\qquad
 L>b+h+1,\qquad 3b/(L-h)\le\epsilon .
$$
Here L is a fixed large number as d grows. For a vector w of norm at most one in a Euclidean space set
$$
 \Phi_w(z)=(1-\theta)\left[\|z\|^2/2+3p_b(\|z+hw\|)+
                      3(\|z\|-L)_+^2/2\right]
                      +5\theta\|z\|^2/4 .
$$
The common last radial correction inside the brackets restores high curvature far from the origin. It will keep the alternative minimizers inside the unit ball.

All these profiles have curvature in $[1+6\epsilon,4-5\epsilon]$. Inside radius L the bracket has curvature between 1 and 4 because $p_b(\|\cdot\|)$ has curvature in $[0,1]$. Outside radius L the radial correction has curvature in $[0,3]$, while $3p_b(\|z+hw\|)$ has Hessian norm at most $3b/(L-h)\le\epsilon$. Mixing with curvature $5/2$ proves the claim. The bounds across the interfaces follow by continuity of the gradients and integration on segments.

Draw u uniformly from the unit sphere, independently of the private tape, and put $P=I-uu^\top$. Use
$$
 f_u(x)=2(u^\top x)^2+T^2\Phi_0(Px/T)-4u^\top x .
$$
Its unique minimizer is u and its initial gap is 2. For each nonzero x, set $r_x=\|Px\|/T$ and report
$$
 \begin{split}
 C(x)&=\operatorname{clip}_{[-bh,bh]}
 \left[p_b\left(\sqrt{[r_x^2+h^2+2h u^\top x/T^2]_+}\right)-p_b(r_x)\right],\\
 Y(x)&=f_u(x)+\tfrac32(1-\theta)T^2 C(x).
 \end{split} \tag{3}
$$
Use $Y(0)=0$, including any repeats. This rule knows only u and the current point. Its error is at most $(1-\theta)\lambda T^2$ because $3bh/2=\lambda$. Since $(1-4\epsilon)(1+\epsilon)^2<1$, there is strictly positive slack of order $t^2$ for fixed $\epsilon,\lambda$ at all sufficiently large d.

## 3. A short projection for each list

Fix a private tape. For each possible list include zero, write S for the span of the sites and $U=P_Su$. Fix any small constant $\xi>0$. Except on a set of u of probability $e^{-\Omega_{\epsilon,\xi}(B)}$, simultaneously for every list,
$$
 \|U\|\le1/\sqrt2+\epsilon
$$
and there is an orthogonal projection $r_0$ of u onto a subspace of S such that
$$
 \|r_0\|\le T,\qquad |(u-r_0)^\top z|\le\xi T\|z\|
 \quad\text{on every chord z of the list}. \tag{4}
$$
For the first claim use spherical projection concentration for dimensions at most $k$ and a union bound over $2^B$ lists. To see the second, put $N=\lceil\xi^{-2}\rceil$. With the stated probability all spans of at most N chords of any one list have projection norm at most T. Indeed there are at most $2^B(N+1)(d+1)^{2N}$ such subspaces. Represent u by a standard Gaussian divided by its norm. Except with probability $e^{-\Omega_\epsilon(d)}$ the denominator exceeds $(1-\epsilon/4)\sqrt d$. For each fixed span the upper tail of the Gaussian projection norm at $(1-\epsilon/4)T\sqrt d$ is at most $\exp[-(1-\epsilon/4)^2 T^2d/2+O_N(\log B)]$ by integrating the chi density. Since $B\gg\log d$, the union bound suffices. The first claim follows likewise using chi-square concentration in dimension k.

Start with zero span, projecting u after each added chord. If (4) fails, add an offending chord. This increases squared projection norm by more than $\xi^2 T^2$, so the process must terminate before N additions. In particular $u^\top r_0=\|r_0\|^2$, which will control the shift perpendicular to u.

Fix the selected list and its actual output X. Complete $r_0$ to a vector r of norm T by adding a vector perpendicular to S, u and X. Such a direction exists since $k\le d/2$ and d is large. Then
$$
 n=r/T,\qquad w=Pn,\qquad \|n\|=1,\qquad \|w-n\|\le T .
$$
Equation (4) remains valid with r in place of $r_0$. These vectors are used only for compatibility on this run. They do not enter the true objective or (3).

## 4. Two compatible objectives

For each of $\beta=0$ and $\beta=\sqrt2(1-10\epsilon)$ consider
$$
 \widetilde f_\beta(x)=2(u^\top x)^2+T^2\Phi_w(Px/T)
             +4[\beta U-(1+\beta)r]^\top x+H_\beta(Px). \tag{5}
$$
To construct $H_\beta$ prescribe on the projected sites the data
$$
 Px\mapsto -4(1+\beta)(U-r)^\top x .
$$
By (4) and $\|Pz\|\ge\|z\|/2$ on all chords for large d, the data have Lipschitz constant at most $20\xi T$. Apply the [smoothing lemma](safety.md#2-a-smooth-alternative-explanation-of-a-batch) to these values divided by $\epsilon$ and multiply back. This gives $H_\beta$ on $u^\perp$ with $\epsilon$-Lipschitz gradient, zero value and gradient at zero, and approximation error at most $4000\xi^2T^2/\epsilon$ on the data. The resulting curvature of (5) lies in $[1,4]$.

At $\|x\|=1$ the radial derivative of the first two terms of (5) is at least
$$
 4-3\theta/2-3(L+b)T .
$$
Indeed writing $q=\|Px\|$ the unshifted quadratic and outer correction in the brackets of $\Phi_w$ contribute $q^2+3q(q-LT)_+\ge4q^2-3LT$, and the shifted Huber term costs at most $3bT$. The final smooth term costs at most $\epsilon$ in the radial derivative. The linear term costs at most
$$
 4(1-10\epsilon)(1+\sqrt2\epsilon)+4(1+\sqrt2)T .
$$
Thus the total outward derivative is strictly positive at every unit point for large d, for both choices of $\beta$. Convexity puts the unconstrained minimizers inside the ball.

It remains to check the reports. On each nonzero site the linear term plus the prescribed data equals $-4u^\top x$. The true difference due to the shifted Huber term, in its normalized units, is
$$
 C_w(x)=p_b(\|Px/T+hw\|)-p_b(r_x),\qquad |C_w(x)|\le bh.
$$
Uniformly over the list,
$$
 |C_w(x)-C(x)|\le O_{b,h}(\xi+T). \tag{6}
$$
Indeed $|u^\top x|\le(1+\xi)T\|x\|$ and
$$
 |u^\top x-r^\top Px|\le [\xi+(1+\xi)T]T\|x\|.
$$
Consequently the squared arguments of the first Huber term in $C_w$ and in (3) differ by at most $O_h(T^2+(\xi+T)r_x)$, using $1-\|w\|^2\le T^2$ and $\|x\|/T\le2r_x$. Taking the positive part does not increase the discrepancy. For bounded $r_x$ use that $y\mapsto p_b(\sqrt y)$ is $1/2$-Lipschitz on $[0,\infty)$. For $r_x>2h+1$ divide the squared discrepancy by the sum of the norms, at least $r_x-h$, then use the b-Lipschitz bound for $p_b$. Clipping cannot increase the difference, proving (6).

At a nonzero site (3) and (5) therefore differ by at most
$$
 (1-\theta)\lambda T^2 + O_{b,h}(\xi+T)T^2 +4000\xi^2 T^2/\epsilon .
$$
At zero the absolute discrepancy is $3(1-\theta)T^2h^2\|w\|^2/2\le(1-\theta)\lambda T^2$ since $h<b$. Choose $\xi$ small after $\epsilon$ and then take d large. By the slack in (3) both discrepancies are less than $\delta$. For either alternative a causal error rule clips (3) into the alternative's allowed intervals at all sites. Thus the selected transcript and X are reproduced. Every-run safety applies to both alternatives, even though their construction used the realized tape and output.

## 5. Bounding all decisions

Safety for (5) with $\beta=0$ gives $\|X\|=O(T)$ because the gradient at zero has norm at most $(4+3h)T$ and the function is 1-strongly convex. Write $x=n^\top X/T$, so $|x|=O(1)$, $r^\top X=T^2x$. On this bounded scale
$$
 \begin{split}
 2(u^\top X)^2+T^2\Phi_0(PX/T)&\ge T^2[F(x)-O(\epsilon)],\\
 2(u^\top X)^2+T^2[\Phi_w(PX/T)-\Phi_w(0)]+H_\beta(PX)
 &\ge T^2[x^2/2+3p_b(x+h)-3h^2/2-O(\epsilon+T)] .
 \end{split} \tag{7}
$$
To check these, drop the nonnegative outer correction and pay $O(\epsilon T^2)$ for mixing and smoothing. Adding the missing component along u in the Huber argument costs at most $(u^\top X/T)^2/2$ before the factor 3, by the $1/2$-Lipschitz property in the squared argument. The axial quadratic pays this cost and completes the ordinary squared norm. Replace w by n at cost $O(T)$ in normalized units, then project onto n and use monotonicity in absolute value. All constants here remain bounded as $\epsilon\downarrow0$.

By (7) safety for the two choices of $\beta$ forces, respectively,
$$
 A(x)\ge-O(\epsilon+T),\qquad
 4U^\top X/T^2\le 4x+A(x)/[\sqrt2(1-10\epsilon)]+O(\epsilon+T).
$$
In particular the true decrease with $u^\top X$ replaced by $U^\top X$, divided by $T^2$, is bounded above by $J(x)+O(\epsilon+T)$ on the good event.

This replacement preserves expectation **before** any restriction to the good event. Indeed for each list, reflection of u through its span S preserves (3) at every listed site, including the radial term since $\|Px\|^2=\|x\|^2-(u^\top x)^2$. The entire adaptive path and output for this list are invariant. Summing over lists yields $\mathbb E u^\top X=\mathbb E U^\top X$. The replaced decrease is at most 4 off the good event, whose probability is $o(t^2)$ for fixed $\epsilon,\xi$. Averaging over u lower bounds the worst expected gap by the average gap since the clean objective and report rule were fixed before the private draw.

Finally let d tend to infinity, then $\epsilon$ to zero. The scalar x is bounded independently of both. By compactness and continuity, the limiting supremum under $A(x)\ge-O(\epsilon+T)$ is at most the maximum in (2). Since $T/t\to1$ in these successive limits, this proves $\limsup G/t^2\le V(\lambda)$ and completes (1).
