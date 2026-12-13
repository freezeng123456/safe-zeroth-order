# A lower bound for large displacements in an exact batch

Let $1\le j\le N\le d$, $N-j\ge d/2\ge2$, and let $g$ be the first $j$ coordinates of a uniform point on the radius-$R$ sphere in $\mathbb R^N$, $R\ge1/2$. Take $t\sim U[1,2]$ independently and $q=\epsilon t$, $0<\epsilon\le1/4$. Fix any $a$ and invertible $j\times j$ matrix $B$. Observe only
$$
 z=g+q h(g),\qquad h(g)=B^{-1}D(a+Bg)
$$
with componentwise $D=\psi_A^{-1}\circ\psi_B-\mathrm{id}$, where
$$
 \psi_A(x)=1.5x-.625[(x-.05)_+^2-(x-.45)_+^2],\qquad
 \psi_B(x)=1.5x-1.5(x-.541)_+^2 .
$$
Use $D$ on $[-1,1]$ with tangent extensions outside. The extensions do not affect experiments with all arguments in $[-1,1]$.

**Claim.** Define
$$
 H_j=(3/2)^j(8e)^{j-1},\quad
 K_j=4(j+1)(4j+1)2^j,\quad
 C=j(4j+2)+j^2(K_j+2)\sqrt d .
$$
For every measurable estimator $m$,
$$
 \mathbb E\|g-m(z)\|^2
 \ \ge\ \frac{\Pr\{\epsilon\|h(g)\|\ge H_j\}^3}{432 C^2}.
$$
The constants are uniform in $a,B$ and $C^2\le d\exp(O(j))$. The bound also holds conditionally on a pilot fixing the design and leaving the stated independent laws. It concerns the displayed observation model. Applying it to a different interpolation of the profiles needs a separate argument.

## Tangent and small errors

The profile $D$ is $C^1$ with $|D'|\le1$. Its only nonpolynomial branch lies in $.05<x<23/60$, where
$$
 D(x)=.05-x+\frac{1.5-\sqrt{2.25-3.75(x-.05)}}{1.25}.
$$
Before this branch $D=0$, and afterwards through $x=1$ it is $\psi_B(x)-.125-x$. Write $J=Dh(g)$ for the Jacobian of $h$. It is similar to the diagonal matrix with entries $D'(a_i+(Bg)_i)$. Set
$$
 F=-\epsilon(I+qJ)^{-1}h,\qquad
 \alpha=(1+\|F\|^2)^{-1/2},\qquad \beta=\alpha F .
$$
The vector $V=(\alpha,\beta)$ in $(t,g)$ coordinates is tangent to every fiber of $z$ since $V\cdot\nabla z=0$. Let $p$ denote the joint density, extended by zero. The estimate used below is
$$
 \sum_{\ell=1}^j\left(
 \|\partial_t(p\alpha\beta_\ell)\|_{\rm TV}+
 \sum_{i=1}^j\|\partial_{g_i}(p\beta_i\beta_\ell)\|_{\rm TV}
 \right)\le C. \tag{1}
$$
Here derivatives are measures, including endpoint contributions.

For smooth $m$, take $T_\delta$ to be Euclidean projection onto the closed radius-$\delta$ ball. Integrate by parts against the fields $p\beta_\ell V$ with respective tests $[T_\delta(g-m(z))]_\ell$. The terms from differentiating $m$ vanish by tangency. The derivative of $T_\delta$ is positive semidefinite and equals the identity in the open ball. Thus
$$
 \mathbb E[\|\beta\|^2\,1_{\{\|g-m(z)\|<\delta\}}]
 \le \mathbb E[\beta^\top DT_\delta(g-m(z))\beta]\le C\delta .
$$
One can mollify the projection first, preserving positivity and the bound $\delta$, then use Fatou's lemma for the open ball. With $b=\mathbb E\|\beta\|^2$ this gives MSE at least $\delta^2(b-C\delta)$, hence $4b^3/(27C^2)$ by choosing $\delta=2b/(3C)$. Smooth functions are dense in $L^2$ of the compactly supported law of $z$, extending the result to all estimators with finite risk.

## Variation estimate

A continuous piecewise smooth function with range in $[-1,1]$ and at most $L$ preimages of almost every level has variation at most $2L$, by counting crossings in each finite partition and integrating over levels. For fixed $g$, $F$ as a function of $t$ has common denominator of degree at most $j$ and numerators of degree at most $j-1$. Thus $\alpha\beta_\ell=F_\ell/(1+\|F\|^2)$ has variation at most $4j$ on $[1,2]$.

Fix $t$ and all $g$ coordinates except $s=g_i$. There are at most $4j+1$ intervals with fixed branches, using the knots $.05,23/60,.541,1$. On each interval
$$
 F=-\epsilon B^{-1}\left(\frac{D(x_r)}{1+qD'(x_r)}\right)_{r=1}^j,\qquad x=a+Bg .
$$
Each quotient has numerator of total degree at most two and denominator of degree at most one in $s$ and the square roots of affine functions of $s$. On a radical branch multiply both by the radical to see this. Write $F_\ell=P_\ell/Q$ with degrees at most $j+1,j$, respectively, and $Q$ nonzero on the interval. A level $y$ of $\beta_i\beta_\ell$ solves
$$
 P_iP_\ell-y\left(Q^2+\sum_r P_r^2\right)=0 .
$$
Absorb constant radicals and combine proportional affine radicands, which are positive on this interval. The remaining $r\le j$ affine factors have distinct simple zeros, so no nonempty product is a square in $\mathbb R(s)$. Consequently their square roots admit all $2^r$ independent sign changes over $\mathbb R(s)$. Indeed, adjoining them successively, if the next square root were already in the field it would be an eigenvector of each previous sign change, hence a rational multiple of one square-root monomial, contradicting the square-class condition.

Except for a possible constant level the displayed expression is a nonzero field element. Multiplying its sign conjugates gives a nonzero polynomial of degree at most $(2j+2)2^j$ after replacing even powers of radicals. It vanishes at every original solution. Counting crossings over all intervals gives variation at most $K_j$ for each $\beta_i\beta_\ell$.

The $g$ density is proportional to $(1-\|g\|^2/R^2)^{(N-j-2)/2}$ inside the ball. On each coordinate line it is unimodal with variation twice its supremum, including jumps. The integral of these suprema over the remaining coordinates equals the one-coordinate density at zero,
$$
 \frac{\Gamma(N/2)}{R\sqrt\pi\,\Gamma((N-1)/2)}
 \le \frac{\sqrt{(N-1)/2}}{R\sqrt\pi}\le\sqrt d,
$$
by Cauchy–Schwarz. Applying the product variation bound line by line, including the two $t$ endpoints, proves (1).

## From a large displacement to tangent energy

Fix $g$ with $\epsilon\|h\|\ge H_j$, write $u=h/\|h\|$, and consider
$$
 P(t)=u^\top\operatorname{adj}(I+\epsilon t J)u .
$$
It has degree at most $n=j-1$ and $P(0)=1$. On at least half of $[1,2]$ we have $|P(t)|\ge(8e)^{-n}$. For $n=0$ this is immediate. Otherwise, if the strict sublevel had measure greater than $1/2$, select $n+1$ ordered points in it spaced by at least $1/(2n)$ using measure quantiles. Lagrange interpolation at zero bounds the sum of the absolute weights by $(4n)^n 2^n/n!\le(8e)^n$, a contradiction. Since $0<\det(I+\epsilon tJ)\le(3/2)^j$, on this half
$$
 \|F\|\ge |u^\top F|\ge\epsilon\|h\|(8e)^{-n}(3/2)^{-j}\ge1 .
$$
Thus $\mathbb E_t\|\beta\|^2\ge1/4$ there in the sense of averaging over the entire $t$ interval for this fixed $g$. Substituting $b\ge\Pr\{\epsilon\|h\|\ge H_j\}/4$ proves the claim.
