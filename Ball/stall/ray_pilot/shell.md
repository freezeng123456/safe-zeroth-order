# Masking both values at large radii

This construction extends the [signed-pair cone](family.md). Write physical points as $\gamma x$ and physical values as $\gamma^2 f(x)$, with $\gamma^2=2D=.05184$. The normalized tolerance $\epsilon=.02/(\sqrt{128}\,\gamma^2)$ exceeds $.034$. Use orthonormal $u,w$ and define
$$
 Z=.8u+.6w,\qquad h=-.6u+.8w,\qquad T=\{u,w\}^\perp.
$$
For a nonzero normalized query $x$, put
$$
 z=Z^\top x/\|x\|,\quad r=\|P_{Z^\perp}x\|,\quad t=h^\top x/r,
 \qquad q=\|P_Tx\|=r\sqrt{1-t^2},\quad \beta=w^\top x .
$$
At $r=0$ the rectangle below does not apply.

There is a single admissible objective with $f(0)=0$, $-\nabla f(0)=x_*=u$ and gap $1/2$ in normalized units. On the rectangle
$$
 |z|\le .43,\qquad |t|\le .38
$$
it agrees exactly with the cone for $r\le.75$. For $r\ge.75$ one can report an admissible individual value depending only on $z$ and $\|x\|$. Both statements hold for every point in the rectangle, including the antipode. For the remaining small-radius reporting problem one can therefore use the scalar cone formula below. The [checker](shell_check.py) verifies the numerical inequalities using rational arithmetic.

## Global objective

Take $k=.75$, $A=1.10$, $L=.38$, $B=.8AL=.3344$. Define the compact convex set $\mathcal C$ as the convex hull of the following pairs $(p,a)$.
$$
 (0,0),\qquad (k(s-w),0)\quad (s\in T,\ \|s\|\le1),
$$
$$
 (A d-kw, B+(k/3)A w^\top d)
 \quad(d\perp Z,\ \|d\|\le1,\ |h^\top d|\le L).
$$
Put
$$
 E(x)=\max_{(p,a)\in\mathcal C}\{p^\top x-\|p\|^2/6-a\},\qquad
 f(x)=\|x\|^2/2-u^\top x+E(x).
$$
Every pair has $a\ge\max(0,p^\top u)$, by the last family's bounds $a=B+.2A h^\top d$ and $a-p^\top u=B+.8A h^\top d$. Thus $E$ is nonnegative, vanishing at zero and $u$. Minimizing $a$ at fixed $p$ gives a closed convex penalty, extended by infinity outside the projection of $\mathcal C$. Adding $\|p\|^2/6$ makes it $1/3$-strongly convex, so its conjugate $E$ is convex and 3-smooth. This proves the claims about $f$ and its curvature. In physical units the minimizer is $\gamma u$ and the gap is $D$.

Throughout the rectangle,
$$
 q\ge.924r,\qquad
 \beta/r=.6z/\sqrt{1-z^2}+.8t\le.286+.8t,\qquad |\beta|\le.590r.
$$
For $J(x)=E(x)+k\beta$ a report $j$ for $J$ yields the report $\|x\|^2/2-1.25Z^\top x+j$ for $f$.

## Exact cone through $r=.75$

Let $s=P_T x/q$ and $\theta=\min(1,2(q-\beta))$. Without the last family in $\mathcal C$, the maximizer is $p_0=\theta k(s-w)$, giving
$$
 J(x)=k\beta+k(q-\beta)-k^2/3+\tfrac34[2k/3-(q-\beta)]_+^2.
$$
To verify optimality even with the last family, write $y=x-p_0/3$, $m=q-\theta/4$, $b=rt-.2(1-\theta)$. We have $m\ge0$ since $\theta/4\le(q-\beta)/2\le q$. The linearization $y^\top p-a$ on the first two families is maximized at $p_0$, with value $k(m-w^\top y)\ge0$. Indeed $m-w^\top y=q-\beta-\theta/2$, which vanishes unless $\theta=1$. On the last family the excess over this value is at most
$$
 A\sqrt{m^2+b^2}-km-B,
$$
by projecting $y-(k/3)w$ onto $Z^\perp$.

Here $m\le.60$ since $m=(q+\beta)/2$ for $\theta<1$ and $m=q-.25$ otherwise. Also $|b|\le.285$. This follows directly if $\theta=1$ or $t\ge0$. For $\theta<1$, $t<0$,
$$
 b\ge-.2+r\,[.4(.924-.286)+.68 t]\ge-.285.
$$
The convex function $A\sqrt{m^2+.285^2}-km$ at both ends of $[0,.60]$ is smaller than $B$. The linearization therefore proves optimality on the whole hull.

## A radial interval for $r\ge.75$

Set
$$
 b_0=B/(A-k),\quad r_0=k/3+b_0,\quad r_1=A/3+b_0,\quad
 \lambda_0=\operatorname{clip}_{[0,1]}\frac{r-r_0}{r_1-r_0},\quad c_0=k+(A-k)\lambda_0,
$$
$$
 H(r)=r c_0-c_0^2/6-k^2/6-B\lambda_0,\qquad
 V(r)=k(1-\sqrt{1-L^2})\min(r,r_0).
$$
Define
$$
 W(r)=
 \begin{cases}
 \big[k(.424-.410r)+(.35r-B)_+\big]_+^2/.404 & .75\le r\le1.035,\\
 0 & r>1.035.
 \end{cases}
$$
We show
$$
 H(r)-V(r)\le J(x)\le H(r)+W(r), \qquad V(r)+W(r)<.068<2\epsilon.
$$
The report $j=H(r)+(W(r)-V(r))/2$ thus works without $t$. Outside the rectangle one may clip this same prescription to the permitted interval around the clean value. This defines a fixed error field once a small-radius prescription is chosen.

For the lower bound use the second and third families with weights $1-\lambda_0,\lambda_0$ and take $s=P_Tx/q$, $d=P_{Z^\perp}x/r$. The loss from $H(r)$ is exactly
$$
 (1-\lambda_0)k (1-\sqrt{1-t^2})(r-\lambda_0 A/3).
$$
On $[r_0,r_1]$ the last factor equals $r_0-\lambda_0 k/3$, and above $r_1$ the loss vanishes.

For the upper bound let $\alpha,\lambda$ be the weights of the first and third families. Put
$$
 m'=(1-\alpha-\lambda)ks+\lambda A d,\quad
 c=k(1-\alpha)+(A-k)\lambda,\qquad
 R=\|P_{Z^\perp}x-.2\alpha h\|.
$$
The objective in $J$ equals
$$
 (m')^\top (P_{Z^\perp}x-.2\alpha h)-\|m'\|^2/6
 -(1-\alpha)^2k^2/6+\alpha k\beta-\lambda B.
$$
Since $\|m'\|\le c$ and $R\ge r-.2\ge A/3$, the first two terms are at most $Rc-c^2/6$. The square-root tangent gives $R-r\le-.2\alpha t+.02\alpha^2/r$. For $t\ge0$ use $c\ge k(1-\alpha)$ on the linear term. For $t<0$ use $c\le A$ there and $r\ge.75>.2A/(.8k)$. Together with the bound on $\beta$ this gives
$$
 c(R-r)+\alpha k\beta
 \le \alpha k(.590r-.076)+\alpha^2(.15L+.02A/.75).
$$
In particular, with $U=r-c_0/3$, the excess over $H$ is bounded by
$$
 \alpha k(.590r+.174-U)
 +(\lambda-\lambda_0)((A-k)U-B)
 -\alpha^2(k^2/6-.15L-.02A/.75)
 -(c-c_0)^2/6.
$$
The second term is nonpositive by the definition of $\lambda_0$, and the quadratic terms are nonpositive. For $1.035\le r\le r_0$, the linear coefficient of $\alpha$ is at most $k(.424-.410\cdot1.035)<0$. For $r_0\le r\le r_1$ it is bounded by $k(.590r_1+.174-b_0)<0$ and decreases above $r_1$.

On $[.75,1.035]$ use $\lambda_0=0$ and expand the last square. The coefficient of $-\alpha^2$ now exceeds $.101$. The mixed term $.0875\alpha\lambda$ plus the linear term in $\lambda$ is at most $\alpha(.35r-B)_+$, since $0\le\alpha,\lambda\le1$ and $.35(r-.25)-B<0$. Maximizing the resulting quadratic in $\alpha$ gives $W$. The sum $V+W$ is convex on this interval, with both endpoints below $.068$. For larger radii $V$ alone is at most $V(r_0)<.068$.
