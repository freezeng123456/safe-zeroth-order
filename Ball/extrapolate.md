# Adaptive orthogonal blocks with extrapolated steps

[Batch comparison](batch.md) · [Earlier two-block bound](feedback.md) · [Exact arithmetic checks](extrapolate_check.py)

For $k/d\to1/2$, exact readings, and the same fixed clean function as in the [working brief](BRIEF.md), the unrestricted private minimax expected objective gap satisfies
$$
\boxed{\limsup_{d\to\infty} V_{d,k}\le 1.021518544.}
$$
The bound also holds when the normalized noise scale $c_d\to0$ and errors are causal. A two-block rule already gives **1.030947** against the one-block limit **1.04**. These are bounds on worst expected loss. They give no ordering of the algorithms for any particular objective.

The algorithm takes a projected negative gradient step at each new anchor. It never measures in a previously used direction. The step multiplier is largest near the beginning. The key proof device is to retain the squared gradient difference in the interpolation inequality after *every* update. Its coefficient stays constant.

## 1. Algorithm and bounds with a fixed number of blocks

Split the $k$ calls evenly across $n$ blocks, rounding block sizes to integers. Start at $z=0$, $Z=\mathbb R^d$. In each block draw a fresh uniform orthogonal frame in $Z$, the complement of the directions already used. Let $Q$ be the projector onto the measured subspace. At the ideal gradient level the update is
$$
z\gets z-\tfrac{\beta}{4}Q\nabla f(z),\qquad Z\gets Z\cap\ker Q.
$$
The implementation with values and a radius cap is given in Section 4. For fixed $n$ the following bounds hold in the limit superior as $d$ grows.

| Blocks | Certified upper bound on the gap |
|---:|---:|
| 1 | 1.04 |
| 2 | 1.030947 |
| 4 | 1.026242 |
| 16 | 1.022699 |
| 64 | 1.021814 |

For two blocks the multipliers in time order are $4731246417379/3906250000000$ and $1131482908178671/10^{15}$. The [checker](extrapolate_check.py) produces all the multipliers and verifies the signs of both quadratic coefficients with exact fractions.

## 2. The interpolation inequality can be reused

For the analysis shift the minimum to zero, write $u$ for the minimizer, and put
$$
F(x)=f(x)/2,\quad h(x)=2\|x-u\|^2-f(x),\quad R(x)=-\nabla h(x)/4,\quad a=4/3.
$$
The function $h$ is convex and 3-smooth. The [tangent inequality](batch.md#1-an-inequality-that-keeps-the-change-of-curvature) gives
$$
h(x)/2\ge h(z)/2-2R(z)^\top(x-z)+a\|R(x)-R(z)\|^2.
$$
Keep an upper bound valid for every $x$,
$$
F(x)\le K+\|x\|^2-2w^\top x-a\|R(x)-r\|^2,\qquad w=u-r. \tag{1}
$$
Initially $r=0$, $K=\|u\|^2$, by the tangent inequality at $u$. The variables $K,r,w$ are for analysis only.

At anchor $z$ set $m=R(z)-r$. Use the tangent at $z$ and plug in (1) to bound $F(z)$. This gives another upper bound on $F(x)$,
$$
 K+\|x\|^2-2w^\top x+2m^\top(x-z)-a\|m\|^2-a\|R(x)-r-m\|^2 .
$$
Weight this bound by $\lambda\in[0,1]$ and (1) by $1-\lambda$. Completing the square gives (1) again, with
$$
r'=r+\lambda m,\quad w'=w-\lambda m,\quad
K'=K-2\lambda m^\top z-a\lambda(2-\lambda)\|m\|^2. \tag{2}
$$
In particular the factor $a$ in (1) has not decreased.

## 3. Backward recursion for the multipliers

Write $v_Z$ for orthogonal projection of a vector $v$ onto $Z$. At the start of any remaining sequence of blocks, $z\perp Z$. We seek a conditional bound on the final point $X$ of the form
$$
\mathbb E[F(X)\mid\text{past}]\le K+\|z\|^2-2w^\top z-S\|w_Z\|^2. \tag{3}
$$
With no blocks left use $S=0$. For the next block let $\rho=\operatorname{rank}(Q)/\dim(Z)$, $S_+$ be the guarantee for the subsequent blocks, and $T=(1-\rho)S_+$. The new point is $z'=z+\beta Q(w-m)$ since $w-m=u-R(z)=z-\nabla f(z)/4$. Apply (3) at $z'$ with (2), then average over $Q$. Conditional on the past, $\mathbb EQ=\rho\Pi_Z$ where $\Pi_Z$ is the projector onto $Z$. The change from $K+\|z\|^2-2w^\top z$ is bounded above by
$$
\rho\beta^2\|(w-m)_Z\|^2-2\rho\beta(w-\lambda m)_Z^\top(w-m)_Z
  -T\|(w-\lambda m)_Z\|^2-a\lambda(2-\lambda)\|m\|^2.
$$
Replacing $\|m\|^2$ by $\|m_Z\|^2$ in the last term yields
$-S\|w_Z\|^2+2B w_Z^\top m_Z+D\|m_Z\|^2$ with
$$
\begin{aligned}
 S&=T+\rho\beta(2-\beta),\\
 B&=\rho\beta(1+\lambda-\beta)+T\lambda,\\
 D&=\rho\beta(\beta-2\lambda)-T\lambda^2-a\lambda(2-\lambda).
\end{aligned} \tag{4}
$$
Thus $B=0$, $D\le0$ suffice. At the very start (3) gives the gap bound $2(1-S)\|u\|^2$.

For equal blocks indexed $j=0,\ldots,n-1$ use $\rho=1/(2n-j)$ in the limit, working backward from $S_+=0$. More generally assume $0<\rho+T\le1/2$ with $\rho>0$. This follows inductively as $S$ never exceeds the remaining fraction of the current space that will be measured. Put
$$
 \delta=\beta-1,\qquad \lambda=\frac{\rho\beta\delta}{\rho\beta+T},\qquad
 C(\lambda)=a\frac{2-\lambda}{1-\lambda}.
$$
Now $B=0$ and $D\le0$ exactly when
$$
 \delta\big(C(\lambda)-T-\rho\big)\ge T+\rho. \tag{5}
$$
Indeed $D=(1-\lambda)[\rho\beta-\lambda(C(\lambda)-T)]$. Equality in (5) determines a unique $\delta\in[0,3/13]$. The left side increases strictly there, and $C(\lambda)\ge2a=8/3$ implies $\delta\le(T+\rho)/(2a-T-\rho)\le3/13$ at equality. The finite-block checker rounds $\delta$ upward to a grid of width $10^{-15}$ and $S$ downward on the same grid at each stage. These rounded choices still have $\beta\le5/4$. With fixed $n$ the limiting fractions may be used at finite $d$, incurring $o(1)$ in (3) since the coefficients depend continuously on $\rho$ and all vectors are bounded for a fixed number of steps.

## 4. Feasibility and legal value queries

First analyze the ideal steps without a cap. The following estimates are uniform over clean objectives for each fixed $n$. Let $t=\dim(Z)/d$ at the start of a block. The whole frame can be viewed as a Haar frame exposed one block at a time. Consequently $\|u_Z\|=\sqrt t\|u\|+o_{\mathbb P}(1)$, even though the current point depends on the past. For any vector $b\in Z$ fixed given the past and bounded in norm, $\|Qb\|^2=\rho\|b\|^2+o_{\mathbb P}(1)$ by spherical fourth moments. The ideal iterates are bounded for fixed $n$ even before proving feasibility, by the gradient Lipschitz bound and $\|u\|\le1$.

Let $v=(u-R(z))_Z$. Centering the curvature interval of $h$ at $3/2$ gives
$$
\|v-\tfrac58 u_Z\|\le\tfrac38\|u-z\|.
$$
For instance, $R(z)=M(u-z)$ for a symmetric $0\preceq M\preceq(3/4)I$ by integrating along the segment, with mollification and passage to a subsequence if necessary. If $\|u-z\|\le\|u\|+o_{\mathbb P}(1)$ then
$$
\|\beta v-u_Z\|\le(1-5\beta/8)\|u_Z\|+(3\beta/8)\|u-z\|
 \le\|u_Z\|+o_{\mathbb P}(1),
$$
since $\sqrt t\ge1/\sqrt2-o(1)>3/5$. The new squared distance to $u$ changes by $\|Q(\beta v-u_Z)\|^2-\|Qu_Z\|^2\le o_{\mathbb P}(1)$. Induction proves the assumed distance bound from $z=0$.

The increments are orthogonal. Summing their squared lengths and using $\rho=(t-t_{\rm next})/t$, the squared norm of every ideal anchor is at most
$$
 \left(\frac54\right)^2\int_{1/2}^1
       \frac{(5\sqrt t/8+3/8)^2}{t}\,dt+o_{\mathbb P}(1)
 <0.90+o_{\mathbb P}(1).
$$
The integrand decreases in $t$, so each upper-endpoint rectangle lies below the integral. Its integral is $25/128+(15/16)(1-1/\sqrt2)+(9/64)\log 2$.

For a legal implementation, cap the anchor at radius $0.96$ after each update by radial projection. In a block with $b$ calls draw $b$ orthonormal directions $a_i$ in $Z$ and query at $z+\eta a_i$. Form the estimate
$$
 -\frac1{4\eta}\sum_{i=1}^b (y_i-\overline y)a_i .
$$
The measured subspace is the span of the $a_i$ with coefficient sum zero. Its rank is $b-1$ and it is uniform in $Z$. Remove only this subspace before the next step. No extra call is needed at $z$. With exact readings use $\eta=1/d$ for large $d$. Taylor error in norm is at most $\sqrt b\,\eta/2$. For $c_d\to0$ and $c_d>0$, use $\eta=\sqrt{2c_d/3}$. The [centered estimate](bounds.md) applied conditionally gives a norm error tending to zero in mean square. All queries lie in the ball for large $d$ since $z\perp Z$ and $\eta\to0$.

Couple to the ideal iteration on the same frames. The negative gradient divided by four is 1-Lipschitz, and radial projection onto a ball is nonexpansive. For fixed $n$ the difference of the iterates is $o_{\mathbb P}(1)$ by induction, since the ideal points stay within the cap with probability tending to one. Uniform boundedness for fixed $n$ transfers the expected gap guarantee. The only requirement on errors for this argument is that the next frame remains private until its block is drawn.

## 5. The limit through increasingly many blocks

Use equality in (5), with no rounding. Set $s$ to the ratio of remaining probes to remaining dimension. For a block with fraction $\rho$ the subsequent ratio is $s_+=(s-\rho)/(1-\rho)$. Uniformly as $\rho\downarrow0$,
$$
 \lambda=O(\rho),\qquad
 \delta=\frac{S_+}{8/3-S_+}+O(\rho).
$$
Indeed (5) bounds $\delta\le(T+\rho)/(8/3-T-\rho)$ and substitution in $\lambda$ gives the first estimate. Thus (4) gives
$$
 S-S_+=\rho\left[1-S_+-\left(\frac{S_+}{8/3-S_+}\right)^2\right]+O(\rho^2).
$$
As $s-s_+=\rho(1-s_+)$, this is the forward Euler scheme in increasing $s$ for
$$
 (1-s) S'(s)=1-S(s)-\left(\frac{S(s)}{8/3-S(s)}\right)^2,\qquad S(0)=0.
$$
The right side after division by $1-s$ is Lipschitz on $0\le s,S\le1/2$. The solution stays in $[0,s]$ by comparison with $0$ and $s$. For equal blocks the maximum step is $O(1/n)$, and the accumulated error is $O(1/n)$ by the usual Euler estimate. In particular $S_* = S(1/2)$ solves
$$
 \int_0^{S_*}\frac{dx}{1-x-(x/(8/3-x))^2}=\log 2.
$$
The denominator is positive and concave on $[0,1/2]$, so the integrand is convex. The [checker](extrapolate_check.py) encloses the integral using midpoint and trapezoid sums with rational outward rounding. It verifies
$$
 0.489240728<S_*<0.489240731,\qquad
 1.021518538<2(1-S_*)<1.021518544.
$$
These last two inequalities bracket the value of the **upper bound**. They are not minimax lower bounds. Taking the dimension limit first for each fixed $n$ and then letting $n$ grow suffices for the unrestricted minimax assertion. No uniform approximation for a growing number of noisy blocks is assumed.
