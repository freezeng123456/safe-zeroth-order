# Sharp stationary approximation on a ball

Let $f:\mathbb R^m\to\mathbb R$ be 1-strongly convex and 4-smooth, with $f(0)=0$. Smoothness means a Lipschitz gradient. Write $q(x)=\|x\|^2/2$. On either $D=\mathbb R^m$ or $D=\{x:\|x\|\le R\}$ with $R>0$, define
$$
A=\sup_D(f-4q),\qquad B=\sup_D(q-f).
$$
Both are nonnegative. Assume they are finite, as is automatic on the ball.

**Theorem.** There exists a globally 1-strongly convex, 4-smooth $F$ with $F(0)=0$, $\nabla F(0)=0$ and
$$
-A\le F(x)-f(x)\le B\qquad(x\in D).
$$
Both constants are individually necessary. In particular the minimum uniform error on $D$ is $\max(A,B)$.

**Necessity.** Every such stationary $F$ satisfies $q\le F\le 4q$ by the curvature bounds at zero. Consequently $\sup_D(f-F)\ge A$ and $\sup_D(F-f)\ge B$. This also rules out finite uniform error when either global supremum is infinite.

## Global construction

Put $H=f-q$. Subtracting $q$ from the lower and upper first-order bounds for $f$ shows that $H$ is convex and 3-smooth. Write $H^*(p)=\sup_x(\langle p,x\rangle-H(x))$. The extended-valued function
$$
J(p)=H^*(p)-q(p)/3
$$
is closed and convex. Indeed,
$$
H^*(p)=\sup_y\left[\langle p,y\rangle-H(y)
                    +\frac{\|p-\nabla H(y)\|^2}{6}\right].
$$
Dropping the square gives one inequality. For the other, evaluate the conjugate at $x=y+(p-\nabla H(y))/3$ and use the smooth upper bound at $y$. Subtracting $q(p)/3$ leaves a supremum of affine functions.

Since $H\le 3q+A$ globally, $J\ge -A$. Also $J(0)=-\inf H=B$. Define
$$
K(p)=q(p)/3+\max\{0,J(p)-B\},\qquad G=K^*.
$$
Then $K$ is proper, closed and $1/3$-strongly convex, with $K(0)=0$ and $K\ge q/3$. Thus $G(0)=0$ and $\nabla G(0)=0$. In detail, the maximizer $p_x$ defining $G(x)$ exists by quadratic growth and is unique by strong convexity. The relation $x\in\partial K(p_x)$ gives
$$
\langle x-y,p_x-p_y\rangle\ge \|p_x-p_y\|^2/3.
$$
It follows that $p_x$ is 3-Lipschitz in $x$. The supporting inequalities for $G$ at $x$ and $y$ with slopes $p_x,p_y$ imply $\nabla G(x)=p_x$, so $G$ is convex and 3-smooth.

The bound $J\ge-A$ gives $H^*-B\le K\le H^*+A$. Conjugation reverses the inequalities and $H^{**}=H$, hence
$$
H-A\le G\le H+B.
$$
Taking $F=q+G$ proves the theorem on all of $\mathbb R^m$.

## Reduction from the ball to the global case

Now compute $A,B$ on the ball alone. Put $s=R^2/2$. Both $H-3q$ and $-H$ are concave, and each attains its maximum on the ball. There are $\alpha,\beta\ge0$ such that **globally**
$$
H-3q\le A+\alpha(q-s),\qquad -H\le B+\beta(q-s).
$$
To see this, at a maximizer $y$ of the first function its gradient is zero in the interior or an outward normal $\alpha y$ on the boundary. In the interior take $\alpha=0$. In the boundary case apply the concave tangent bound and use
$\langle y,x-y\rangle=q(x)-s-q(x-y)\le q(x)-s$.
The second function gives $\beta$ in the same way.

Set
$$
\lambda=\frac{3}{3+\alpha+\beta},\qquad T=\lambda(H+\beta q).
$$
The function $T$ is convex, vanishes at zero and has gradient Lipschitz constant at most $\lambda(3+\beta)\le3$. The two global inequalities imply
$$
T-3q\le \lambda(A-\alpha s),\qquad -T\le \lambda(B-\beta s).
$$
Apply the global construction to $q+T$ to get a convex 3-smooth $G$ with $G(0)=0$, $\nabla G(0)=0$ and
$$
T-\lambda(A-\alpha s)\le G\le T+\lambda(B-\beta s).
$$
On the ball both comparisons below are nonnegative by the definitions of $A,B$ and $s$.
$$
\begin{aligned}
T-\lambda(A-\alpha s)-(H-A)
 &= (1-\lambda)(A+3q-H)+\lambda\alpha(s-q),\\
H+B-T-\lambda(B-\beta s)
 &= (1-\lambda)(H+B)+\lambda\beta(s-q).
\end{aligned}
$$
Therefore $H-A\le G\le H+B$ throughout the ball, and $F=q+G$ works.

The curvature and stationarity guarantees hold globally. The error guarantee applies only on the chosen domain. For instance $f=q+\langle a,x\rangle$ with $a\ne0$ has finite $A,B$ on every ball, but $F-f\ge-\langle a,x\rangle$ is unbounded above on $\mathbb R^m$ for every normalized stationary $F$.
