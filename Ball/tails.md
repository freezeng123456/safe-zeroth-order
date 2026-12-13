# Private improvement at every fixed noise scale

[Model](README.md) · [Small-error rule](bounds.md) · [Code](probe.py) · [Lower obstruction for large errors](bayes_perceptron.md)

Let $d\ge4$, $n=\lfloor k/2\rfloor$ and $p'=n/d$. The following paired rule gives a positive improvement over 2 on the **entire smooth class**, for each fixed c and all sufficiently large d. The improvement is uniform in d once d is large enough, although it can be extremely small.

## 1. A thresholded orthogonal design

Use a Haar orthonormal frame $q_1,\ldots,q_n$. Fix
$$
 T_0=15/4,\quad h=5/8,\quad L=3h/2,\quad
 s=\frac{2c/h+2L}{T_0-2L},\qquad
 b=s+2,\qquad \lambda=c/h+Lb.
$$
Let S be $\sqrt d$ times one coordinate of a uniform unit vector. Its absolute first moment above level t is
$$
 M_d(t)=\mathbb E[|S|\mathbf1_{|S|>t}]
 =\frac{2\sqrt d\,\Gamma(d/2)}{(d-1)\sqrt\pi\,\Gamma((d-1)/2)}
 (1-t^2/d)_+^{(d-1)/2}.
$$
Set $D_0=(4-T_0)^2/6$ and $\alpha=\min(D_0/5,T_0 M_d(s)/16)$. For each pair compute
$$
 H_i=\frac{\sqrt d}{2h}\left(Y(-hq_i)-Y(hq_i)\right),
 \qquad D_i=\operatorname{sign}(H_i)\mathbf1_{|H_i|>\lambda}.
$$
Return $z=\alpha\sum_i D_i q_i/\sqrt d$. This uses $2n\le k$ calls. Its norm is at most $\alpha/2$. The bound is
$$
 \boxed{\quad V(d,c)\le2-\min\{D_0/2,\ p'\alpha T_0 M_d(s)/8\}.\quad} \tag{1}
$$
When $d>s^2$ this is strict. At fixed c, $M_d(s)\to\sqrt{2/\pi}\exp(-s^2/2)>0$. The constants in this proof favor a transparent uniform guarantee over empirical performance. The [centered rule](bounds.md) is preferable when its guarantee is stronger.

## 2. Protect against misleading curvature

Let $g=\nabla f(0)$ and $T=\|g\|$. First suppose $T\ge T_0$ and put $v=-g/T$. For a single direction q write $S=\sqrt d\,v^\top q$. The observed statistic has the form
$$
 H=TS+\sqrt d\,B(q)+E,\qquad |E|\le c/h,\quad
 B(q)=\frac{f(-hq)-f(hq)}{2h}+g^\top q.
$$
The function B is odd and L-Lipschitz on the unit ball. Indeed the derivative of $f(x)-5\|x\|^2/4$ is $3/2$-Lipschitz, and the quadratic term cancels in the difference.

For $|S|>s$, decompose $q=q_\perp+Sv/\sqrt d$. Conditional on S, $B(q_\perp)$ has symmetric law. On at least half of this conditional mass its sign agrees with S or it is zero. The Lipschitz bound then gives
$$
 \operatorname{sign}(S)H\ge (T_0-L)|S|-c/h>\lambda.
$$
These directions must contribute with the correct sign, regardless of earlier queries. On the other hand a wrong nonzero sign implies $\sqrt d|B(q)|>Lb$.

To control this second event, the set $\{B(q)>Lb/\sqrt d\}$ has geodesic diameter at most $2\arccos(b/\sqrt d)$ if $b<\sqrt d$. For any two members q and r, oddness and Lipschitz continuity force $\|q+r\|>2b/\sqrt d$. The [spherical isodiametric theorem of Böröczky and Sagmeister, Theorem 1.2](https://real.mtak.hu/114319/2/1812.pdf#page=1) bounds the set's measure by the cap of that half diameter. The negative set has the same measure. For $b\ge\sqrt d$ both sets are empty. Hence the wrong-sign event has probability at most $\Pr(|S|>b)$. Among events of that size the largest integral of $|S|$ comes from the corresponding upper tail. This argument does not require independence between S and B. Consequently
$$
 \mathbb E[SD]\ge M_d(s)/2-M_d(b)\ge M_d(s)/4.
$$
For the last step use $s\ge1$, $b=s+2$ and $(1-x)^r\le e^{-rx}$ for $0\le x\le1$. If both moments are positive, their ratio is at most $\exp(-(d-1)(b^2-s^2)/(2d))\le e^{-3}$.

Summing the linear term in the smoothness bound gives
$$
 \mathbb E[f(z)-f(u)]\le 2-p'(\alpha T_0 M_d(s)/4-2\alpha^2)
 \le 2-p'\alpha T_0 M_d(s)/8 .
$$
The squared term uses orthogonality. For $T<T_0$, the [initial gap inequality](bounds.md) gives $F\le2-D_0$. Displacement raises that gap by at most $2\alpha+\alpha^2/2\le D_0/2$. This proves (1).

## 3. Better tail behavior on shifted quadratics

When the Hessian is $4I$, query the same paired frame at unit radius. The scalar estimate $(Y(-q)-Y(q))/8$ differs from $u^\top q$ by at most $a/\sqrt d$, $a=c/4$, even if the intercept is unknown. Soft threshold at $a/\sqrt d$, retaining the sign and subtracting that amount from the absolute value down to zero. Sum the thresholded coordinates in the frame. Every estimate lies between zero and its true coordinate and has absolute error bounded by $\min(|u^\top q|,2a/\sqrt d)$. No individual outcome is worse than returning zero for this family.

The resulting worst expected loss is at most
$$
 2\left[1-\frac nd\,\mathbb E(S^2-4a^2)_+\right]. \tag{2}
$$
The upper estimate is largest at $\|u\|=1$ since each residual squared component bound increases with the norm. For a known intercept, one probe per direction suffices and n can be replaced by k. In either case, when $\log d\ll a^2$ and $\limsup 2a/\sqrt d<1$, the log of the guaranteed improvement in (2) is
$$
 (1+o(1))\frac d2\log(1-4a^2/d).
$$
For instance bound the integral above by d times the tail probability and below by the probability that $4a^2+1<S^2<4a^2+2$. The density of $S^2$ is proportional to $x^{-1/2}(1-x/d)^{(d-3)/2}$ on $(0,d)$, so the two log bounds differ from the claimed leading term by $O(\log d)$ in this regime. The [adaptive obstruction](bayes_perceptron.md) provides the matching upper bound on possible improvement for shifted quadratics. The full smooth class still has a gap in the exponent.
