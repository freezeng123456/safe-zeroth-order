# A single stationary alternative for every fixed design

At $d=128$, $k=64$, $\delta=.02/\sqrt{128}$ and $D=.00648$, every privately randomized fixed batch satisfying the [full safety requirement](span.md) has a scored quadratic and a fixed error field with
$$
 \Pr(X\ne0)<3.88\cdot10^{-24},\qquad
 \mathbb E[f(X)-\min f]>D-2.52\cdot10^{-26}.
$$
The scored quadratic has eigenvalues 1 once and 3.05 otherwise. Its starting gap is $D$ and $f(0)=0$. The bound uses only expected nonincrease on each stationary instance. The two objectives and their fields are fixed before the private tape. The stationary function agrees with the scored reports to oracle precision except in a small spherical cap of directions. No transcript-dependent choice of stationary function is needed.

## Construction

Write $\gamma=\sqrt{2D}$, $d_0=D/3$, $e=.00176775<\delta$, $q(x)=\|x\|^2/2$. For a unit vector $u$, decompose $x=tu+s$ with $s\perp u$. For $0<a<3$ let
$$
 f(x)=q(x)+\tfrac a2\|s\|^2-\gamma t .
$$
Its minimizer is $\gamma u$ in the ball. Define
$$
 \beta(z)=\frac{3az}{3-a+az},\quad
 G(x)=\max_{0\le z\le1}\left[\tfrac{\beta(z)}{2}\|s\|^2-z\gamma t-z^2d_0\right],
 \qquad F(x)=q(x)+G(x)+d_0-2e .
$$
The stationary offset satisfies $|F(0)|=|d_0-2e|<e$.

**Global curvature.** The [stationary approximation argument](fit.md) motivates working in dual coordinates. Write $p=w-z\gamma u$ with $w\perp u$. Set
$$
 K(p)=\frac{\|p\|^2}{6}+\frac{3-a}{6a}\,\frac{\|w\|^2}{z},
 \qquad 0\le z\le1 ,
$$
with value $+\infty$ elsewhere. At $z=0$ the perspective term is zero for $w=0$ and infinite otherwise. This term is closed convex, as $\|w\|^2/z$ is the supremum of $2v^\top w-z\|v\|^2$ over $v\perp u$ for $z\ge0$. Hence $K$ is $1/3$-strongly convex and minimized at $p=0$. Maximizing $p^\top x-K(p)$ first in $w$ gives exactly $G(x)$ above, using $\gamma^2/6=d_0$. The unique maximizer $p_x$ satisfies $x\in\partial K(p_x)$, so
$$
 (x-y)^\top(p_x-p_y)\ge \|p_x-p_y\|^2/3 .
$$
Thus $G$ is convex with 3-Lipschitz gradient $p_x$ and $\nabla G(0)=0$. This proves global 1-strong convexity and 4-smoothness of $F$, with minimizer zero.

A direct curvature check gives the same constants. On an interior maximizing branch, with $Q=I-uu^\top$,
$$
 \nabla^2G=\beta Q+
 \frac{(\beta' s-\gamma u)(\beta' s-\gamma u)^\top}
 {2d_0-\beta''\|s\|^2/2}.
$$
The second term is at most $3I-\beta Q$ by Cauchy–Schwarz since $(\beta')^2/(3-\beta)=-\beta''/2$ and $\gamma^2/3=2d_0$. On the endpoint branches the Hessian is just $\beta Q$. The dual argument covers the joins.

## Agreement outside the cap

At $z=1$ the expression defining $G$ equals $f-q-d_0$. Subtracting this endpoint gives
$$
 F(x)+2e-f(x)
 =\max_{0\le z\le1}(1-z)
 \left[(1+z)d_0+\gamma t-\frac{a(3-a)}{2(3-a+az)}\|s\|^2\right]\ge0 .
$$
If $t\le c\|x\|$, then $\gamma t\le L\|s\|$ for $L=\gamma c/\sqrt{1-c^2}$. Let $B=L^2/(2a)$ and $r=a/(3-a)$. Maximizing in $\|s\|$ gives the bound
$$
 F(x)+2e-f(x)
 \le\max_{0\le z\le1}\{d_0+B+B(r-1)z-(d_0+Br)z^2\}
 \le d_0+B+\frac{B^2(r-1)^2}{4(d_0+Br)} .
$$
For $a=2.05$ and $c=.76139$ this is less than $4e$. Thus $|F-f|\le2e$ throughout the complement of the cap, at every radius. With $a=1.5$ one can use $c=.72939$. The larger transverse curvature improves the final probability bound by nearly three orders of magnitude.

For each orientation use the same midpoint report $(F+f)/2$ outside the cap on both objectives, except use the supplied zero at zero. Inside the cap report each objective exactly. Both are admissible fixed fields. On the stationary objective expected safety forces $X=0$ almost surely. With the same tape the two runs coincide unless some query enters the cap. This coupling works even for an adaptive method up to its first entry. The next probability estimate requires a fixed batch.

## Averaging

Take $u$ uniform independent of the tape. For each nonzero fixed site, cap entry has probability at most
$$
 \frac{4^{63}(63!)^2}{\pi(126)!}\frac{(1-c^2)^{63.5}}{127c}.
$$
This follows by integrating the spherical coordinate density on $[c,1]$ with the majorant factor $x/c$. A union bound over 64 sites, including correlated or repeated sites, gives movement below $3.88\cdot10^{-24}$ for $a=2.05$, or $3.74\cdot10^{-21}$ for $a=1.5$. Some fixed orientation attains the corresponding upper bound over the private tape. Each time the output is zero its clean gap is $D$, and every other gap is nonnegative. The [rational checks](cone_check.py) keep the difference from $D$ separate because ordinary double precision rounds the lower bound to $D$.
