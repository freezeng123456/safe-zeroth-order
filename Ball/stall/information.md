# How much can an arbitrary adaptive method learn?

Let $D\in(0,.1]$ be a known scale for the initial gap in $[D,2D]$. Write $\epsilon=\delta/D$, $t=d\epsilon^2$. In the [original game](../README.md), with $k=\lfloor d/2\rfloor$, any privately randomized adaptive strategy, **even without a safety constraint**, has a fixed objective of gap $D$ and causal errors on which
$$
 \mathbb E[(f(0)-f(X))_+]/D\le \exp[-\Omega(t)]
 \quad\text{when}\quad 1\ll t\ll\log d .
$$
The bound remains valid for $t\le c_0\log d$ with any sufficiently small fixed $c_0$. This proof uses a localized linear term to cover the whole query ball even when $D$ tends to zero arbitrarily quickly.

## A smooth instance and a replying strategy

Use normalized points $z=x/\sqrt D$ and set
$$
 f_u(x)=D\big[1.25\|z\|^2-\sqrt5\,(u^\top z)\chi(\|z\|)\big].
$$
Here $u$ is uniform on the unit sphere independently of the tape. Take $\chi(r)=1$ through 1, zero after 21, and $1-3s^2+2s^3$ for $s=(r-1)/20\in[0,1]$. The Hessian norm of the perturbation is bounded by $\sqrt5(3\|\chi'\|_\infty+21\|\chi''\|_\infty)\le\sqrt5(.225+.315)<1.5$. Indeed the radial Hessian contributes the two eigenvalues $\chi''$ and $\chi'/r$, multiplied by $u^\top z$, and the product rule gives two more first derivatives. Thus the class constraints hold everywhere by integration. In the inner region the minimizer is $x_*=\sqrt{.8D}\,u$, with gap $D$.

Maintain the projection $w$ of $u$ onto the span of a list of selected query vectors. Initially $w=0$. If reporting the same formula with $w$ in place of $u$ would exceed the allowed error, add this query to the list and update the projection first. Otherwise leave it alone. Then report the formula using $w$. Adding a query makes its reply exact. The policy is causal and deterministic given $u$. Each addition reveals a fresh orthogonal component of squared magnitude greater than $b\epsilon^2$, where $b=1/(5\cdot21^2)$. This follows because the test can fire only at $\|z\|\le21$ and the residual vector is perpendicular to the existing span.

## Counting complete transcripts

Fix a private tape. For each subset $J$ of paid indices, replay the algorithm with updates forced exactly on $J$ and no checks elsewhere. On an update expose the true scalar component on the innovation of that site. A dependent site needs no disclosure. The resulting sites and output are functions of the tape and the exposed coordinates. On the event that the real list is $J$ they coincide with the real run. This argument does **not** condition the prior on previous failures of a test.

Append the output direction to the revealed span and pad to dimension $j+1$, $j=|J|$. The squared norm $p$ of the projection of $u$ there has the ordinary $\operatorname{Beta}((j+1)/2,(d-j-1)/2)$ law. Indeed each axis is chosen before its coordinate is known, so the residual sphere stays uniform. Dependent choices can be skipped and any padding made at the end. The beta moments give
$$
 \mathbb E e^{dp/4}\le 2^{(j+1)/2}
$$
by bounding $\mathbb E p^n=((j+1)/2)_n/(d/2)_n$ above using $(d/2)_n\ge(d/2)^n$ and summing the binomial series.

Let $V=(u^\top X)^2/\|X\|^2$ when $X\ne0$ and zero otherwise. If $V\ge s>0$ on a real run with list $J$, its forced replay has $p\ge\max(s,jb\epsilon^2)$. A union bound therefore gives
$$
 \Pr(V\ge s)
 \le\sqrt 2\,e^{-ds/8}
       (1+\sqrt 2\,e^{-bt/8})^k .
$$
Set $s=e^{-bt/16}$. At $1\ll t\ll\log d$ the logarithm of the last factor is $o(ds)$ and $ds\gg t$. Hence $\mathbb E V\le s+o(s)$. The small numerical constant in this construction is not intended as a prediction at dimension 128.

Finally $\nabla f_u(0)=-\sqrt{5D}\,u$. Strong convexity and completion of a scalar square give $(f_u(0)-f_u(X))_+/D\le(5/2)V$. Average over the private tape and then choose a fixed $u$ with performance no greater than the prior average. No information about future private draws was used.
