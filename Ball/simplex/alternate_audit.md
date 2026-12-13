# Independent audit and a sharp bound with one positive weight

The [threshold and interpolation test](alternate.md) hold under the [global oracle model](../README.md#1-exactly-what-the-algorithm-knows). The threshold is conditional on the reported sites and values. It does not lower-bound worst expected performance over private designs. A direct proof below also yields an exact support formula for arbitrary clouds with one positive weight.

## Interpolation and implementation checks

* The global domain permits the descent step for the tilted function used in smooth convex interpolation. Subtracting the strong convexity quadratic leaves a convex function with upper quadratic remainder constant 3, so dividing by 3 gives a convex 1-smooth function.
* The interval construction works despite overlapping pair constraints. With $P_0=0$, each ordered pair says exactly
  $$
  l_i\le u_j+P_i^\top(x_i-x_j)-\tfrac12\|P_i-P_j\|^2.
  $$
  In the conjugate construction, the expression at $P_i$ is the minimum of these right sides over $j$. The term $j=i$ alone bounds the supremum from above by $u_i$. At zero, $P_0$ attains that supremum. With noisy intervals, $P_i$ at a paid site need not equal the reconstructed gradient. For instance, with one point $x_1=1$, $[l_1,u_1]=[0,1]$, and $P_1=0$, the constructed $H(x)=x^2/2$ on $[0,1]$ has $H'(1)=1$. Only the gradient at the origin is prescribed.
* This proves exact feasibility of a specified initial gradient without a minimizer-radius constraint. At $g=0$ the radius is automatic. For the separating step the existence of one compatible original objective suffices to bound $M\le4\|s\|$. If a stationary fit exists it prevents even randomized strict improvement on this transcript.
* The derivative bound uses $\|P_i-x_i\|\le r_i$ in addition to $\|P_i\|\le r_i$, both consequences of the ball parameterization. The projection proof and the sparse updates of the Gram matrix check out. Strict detection requires a sufficiently long horizon, for instance $T>(k+1)/\gamma^2$ for $\gamma>0$. It gives no finite stopping certificate for the equality case. With no paid readings the maximum over distinct pairs is empty and one can immediately return zero.

For background, [Taylor, Hendrickx and Glineur](https://arxiv.org/abs/1502.05666) give constructive exact interpolation of smooth strongly convex jets. [Simonetto, *Smooth Strongly Convex Regression*](https://arxiv.org/abs/2003.00771) uses latent fitted values and gradients to handle noisy samples. These precedents already give a convex feasibility route by constraining fitted values to intervals. The interval construction above eliminates the latent paid values. No priority claim is intended.

## Exact support for one positive weight

Let $H$ range over convex 1-smooth functions with $H(0)=0$ and $\nabla H(0)=0$. Fix a point $a$, arbitrary points $x_j$, and positive weights $w_j$ with no normalization. Then
$$
\boxed{\displaystyle
\sup_H\left[H(a)-\sum_j w_j H(x_j)\right]
=\min_{0\le r_j\le w_j,\ \sum_j r_j\le1}
\frac{\|a-\sum_j r_j x_j\|^2}{2(1-\sum_j r_j^2/w_j)} .}
$$
Set $0/0=0$ and a positive numerator over zero to $+\infty$. The minimization is convex, by the quadratic-over-linear perspective, and uses one scalar per negative site. A single ridge function with a clipped linear derivative always attains the supremum.

**Upper bound.** Write $p=\nabla H(a)$, $V=H(a)$, and $P_j=\nabla H(x_j)$. Smooth convex interpolation gives
$$
H(x_j)\ge V+p^\top(x_j-a)+\tfrac12\|P_j-p\|^2,
\qquad H(x_j)\ge\tfrac12\|P_j\|^2 .
$$
Mix the first inequality with weight $\lambda\in[0,1]$ and the second with weight $1-\lambda$. Completing the square in $P_j$ gives
$$
 H(x_j)\ge \lambda[V+p^\top(x_j-a)]+\tfrac12\lambda(1-\lambda)\|p\|^2. \tag{1}
$$
Set $\lambda_j=r_j/w_j$, $A=\sum r_j$, $Q=\sum r_j^2/w_j$, $D=a-\sum r_jx_j$. Sum (1) with weights $w_j$ and use $V\le p^\top a-\|p\|^2/2$ since $1-A\ge0$. The objective is at most $p^\top D-(1-Q)\|p\|^2/2$. Maximizing this over $p$ gives the bound including the zero denominator convention.

**Attainment.** Compactness and lower semicontinuity give a minimizer. A zero value is attained by $H=0$. For a positive minimum we have $Q<1$ and $p=D/(1-Q)\ne0$. The partial derivative in $r_j$ is $-p^\top x_j+\lambda_j\|p\|^2$. The first-order conditions give a multiplier $\eta\ge0$ for $A\le1$ with $\eta A=\eta$ and
$$
\lambda_j=\operatorname{clip}_{[0,1]}\left(\frac{p^\top x_j-\eta}{\|p\|^2}\right).
$$
In particular $\sum r_j p^\top x_j\ge\eta+Q\|p\|^2$, whence $p^\top a\ge\eta+\|p\|^2$. Take
$$
 H(x)=\max_{0\le u\le1}\left[u(p^\top x-\eta)-\tfrac12u^2\|p\|^2\right].
$$
The derivative is $p$ times the clipped maximizer, hence 1-Lipschitz. This $H$ is stationary with value zero at the origin. The maximizing scalar is 1 at $a$ and $\lambda_j$ at $x_j$. The objective therefore equals $p^\top D-(1-A)\eta-(1-Q)\|p\|^2/2$, the claimed value.

For example, $a=1/2$, $x_1=1$, $w_1=1/4$ give support $1/24$ at $r_1=1/4$, $p=1/3$, $\eta=0$. All normalized quadratics give zero. A single positive weight does not imply a quadratic extremizer.

## Applying the bound to the all-readings example

Use the notation of [the example](alternate.md), write $a=x_a$, and set
$$
 V_* = \frac{R^2 t^2}{2m^2},\quad
 \theta=1-\frac{h}{m(R-h)},\quad W=\frac{\theta R}{h},\quad
 w_j=\frac Wm,\quad r_j=\frac\theta m.
$$
Rationalizing $h$ gives $h=1/[2(R+\sqrt{1-1/(2m)})]<1/4$, so $0<\theta<1<W$. The identity $h^2/m+(R-h)^2=1$ yields $1-Q=1-\theta h/R=1/[R(R-h)]$ and $D/(1-Q)=(Rt/m)v$. The bound specializes to
$$
 H(a)-W\overline{H(x_j)}\le (1-\theta h/R)V_*.
$$
The quadratic $H(x)=(v^\top x)^2/2$ attains equality. This check uses no optimization over the pair multipliers.

The shifted reports have $b_a=3V_*$ and $b_j=0$. Restoring $f$ with $\tau=f(0)$, the difference of the clean residual values is at least $3V_*-(1+W)\delta$. Since $W>1$, the common offset contributes at most $(W-1)\delta$. Thus
$$
 g^\top(a-W\bar x)\ge 3(\theta h/R)V_*-2W\delta=2W(\delta_*-\delta).
$$
This is the same displacement and margin as in the original proof multiplied by $\theta=1/(1+B)$. The guaranteed step is identical. At $\delta_*$ the stationary quadratic with offset $-\delta_*$ fits, and it remains feasible for every larger tolerance. Omitting the special site allows the identity Hessian. Omitting any other one permits a unit vector supported on its axis and the final axis with coordinate sum $R$, since $R<\sqrt2$. Both alternatives have minimizer zero. The generating objective has minimizer norm $9t/(4m)\le1$, and $\|a\|=t\sqrt{m+1}/m\le1$.

## Feasibility with a single positive lower bound

An additional consequence of (1) is an exact test for $H(a)\ge L>0$, $H(x_j)\le U_j$ with $0\le U_j\le L$. It suffices to find $v$ satisfying
$$
 \|v\|\le1,\qquad v^\top a\ge\sqrt{2L},\qquad
 v^\top(a-x_j)\ge\sqrt{2L}-\sqrt{2U_j}\quad\text{for all }j.
$$
For necessity take $v=p/\|p\|$ and $\lambda=\sqrt{U_j/V}$ in (1), taking the limit from positive $\lambda$ for a zero cap. This gives
$p^\top(a-x_j)\ge(1-\lambda)(V+\|p\|^2/2)$. Divide by $\|p\|$ and use the arithmetic-geometric mean inequality. Include zero with cap zero. Conversely $H(x)=\tfrac12[\sqrt{2L}+v^\top(x-a)]_+^2$ witnesses all constraints.

For arbitrary nonnegative caps there is still an exact convex test. Seek $s\ge\|p\|^2$, $\eta\ge0$ such that
$$
 p^\top a-\eta-s/2\ge L,\qquad
 u(p^\top x_j-\eta)-u^2s/2\le U_j\qquad(0\le u\le1).
$$
Necessity follows from (1) with $s=\|p\|^2$, $\eta=p^\top a-V-s/2$. Sufficiency uses the same clipped ridge as above with $s$ replacing $\|p\|^2$ in the scalar maximization. The continuum of inequalities is equivalent to one auxiliary $z_j\ge0$ per site with $z_j\le U_j$ and $[p^\top x_j-\eta-z_j]_+^2\le2s(U_j-z_j)$. This follows by dualizing $u\le1$ while retaining $u\ge0$, or choosing $z_j=[p^\top x_j-\eta-s]_+$ at the constrained maximum. This formulation applies to a single designated lower bound and arbitrary upper caps. Multiple positive lower bounds still require a joint test such as the original interpolation construction.

## Arbitrary signed weights via partial transport

The same reduction extends to any signs. This is an anchored variant of the [transport formula](transport.md). Related balanced problems appear in [Bołbotowski and Bouchitté](https://arxiv.org/abs/2412.00516) and [Ciosmak](https://link.springer.com/article/10.1007/s00526-026-03466-3). The proof here needs no mass balance, moment balance or affine independence. Positive sites are the rows of $X$ with masses $a_i>0$ and negative sites are the rows of $Y$ with masses $b_j>0$. Let $A=\operatorname{diag}(a)$, $B=\operatorname{diag}(b)$. A partial coupling is a matrix $R\ge0$ with $R\mathbf 1\le a$ and $R^\top\mathbf 1\le b$. Define
$$
 C=A-R B^{-1}R^\top,\qquad D=AX-RY.
$$
Then the exact support over the same normalized functions is
$$
 \boxed{\displaystyle
 \sup_H\left[\sum_i a_i H(X_i)-\sum_j b_j H(Y_j)\right]
 =\min_R\tfrac12\operatorname{tr}(D^\top C^\dagger D).}
$$
The cost is $+\infty$ if a column of $D$ lies outside the range of $C$. The objective is convex in $R$. The single-positive formula is the one-row case of this result.

**Upper bound.** Let $P$ be a matrix with one candidate gradient $P_i$ per positive site and put $q=B^{-1}R^\top P$. Define
$$
 \Phi(P,R)=\langle P,D\rangle_F-\tfrac12\operatorname{tr}(P^\top C P).
$$
For $P_i=\nabla H(X_i)$ and $v_j=\nabla H(Y_j)$, use at $Y_j$ the lower bounds
$$
 H(Y_j)\ge H(X_i)+P_i^\top(Y_j-X_i)+\tfrac12\|v_j-P_i\|^2,\qquad
 H(Y_j)\ge\tfrac12\|v_j\|^2.
$$
Weight the first bounds by $R_{ij}$ and the last by $b_j-\sum_i R_{ij}$. The squared terms reduce to a sum minimized at $v_j=q_j$. For the remaining mass $a_i-\sum_j R_{ij}$ use $H(X_i)\le P_i^\top X_i-\|P_i\|^2/2$. Together they bound the signed objective by $\Phi(P,R)$ for every partial coupling.

**Reverse bound.** Fix any $P$ and minimize $\Phi(P,R)$ over partial couplings. This is a differentiable convex quadratic in $R$, with partial derivative $P_i^\top(q_j-Y_j)$. Optimality supplies nonnegative multipliers $\eta_i,\xi_j$ for the row and column upper bounds, vanishing on slack constraints, with
$$
 P_i^\top(Y_j-q_j)-\eta_i\le\xi_j,
 \qquad\text{equality when }R_{ij}>0.
$$
Use the function
$$
 H(x)=\max_{u\ge0,\,\sum u_i\le1}\left[
 \sum_i u_i(P_i^\top x-\eta_i)-\tfrac12\|P^\top u\|^2\right].
$$
The vector $P^\top u$ is unique at a maximizer by strict concavity in that vector. Taking the two first-order inequalities for maximizing $u$ at two points gives $\|P^\top(u-u')\|^2\le (x-x')^\top P^\top(u-u')$. Thus the unique slope is the 1-Lipschitz gradient. Zero is a maximizer at the origin. At $Y_j$, $u_i=R_{ij}/b_j$ satisfies the first-order conditions by the multiplier inequalities, including complementarity for $\xi_j$. At $X_i$ use $u=e_i$ to lower bound the maximum. Substitution shows that the signed objective is at least
$$
 \Phi(P,R)-\sum_i\eta_i(a_i-\sum_j R_{ij})=\Phi(P,R).
$$
Hence the support equals $\sup_P\min_R\Phi(P,R)$. Jensen's inequality with the unused column mass at zero gives $\sum b_j\|q_j\|^2\le\sum a_i\|P_i\|^2$, so $C\succeq0$. The partial couplings are compact and convex. Sion's minimax theorem permits exchanging the extrema because $\Phi$ is continuous, concave in $P$ and convex in $R$. Maximizing the resulting quadratic in $P$ proves the formula, including its range condition. The supremum is attained since actual gradients in the upper bound satisfy $\|P_i\|\le\|X_i\|$ and the pointwise minimum over $R$ is continuous on this compact set.

**Convex certificate with variable masses.** The condition that the cost for a given $R$ is at most $t$ can be written
$$
 \begin{pmatrix} A & R & D\\ R^\top & B & 0\\ D^\top & 0 & Z\end{pmatrix}\succeq0,
 \qquad \operatorname{tr} Z\le 2t .
$$
This is affine in all masses, $R,Z,t$. The Schur complement gives the equivalence, including singular cases. Zero masses can be removed along with their forced zero rows or columns. Orthogonal projection onto the span of the sites can reduce the size of $Z$.

## Recovering the minimum possible gradient norm

Let $S$ have all paid sites as rows. Write $b_i=y_i-\|x_i\|^2/2$ again and denote the signed support above by $\sigma(w)$, with the positive and negative parts of $w$ as masses. For a feasible transcript let $\mathcal G$ be the set of compatible gradients at zero when the minimizer-radius restriction is relaxed. Then
$$
 \boxed{\displaystyle
 \min_{g\in\mathcal G}\|g\|
 =\sup_{\|S^\top w\|\le1}
 \left[w^\top b-\delta(\|w\|_1+|\mathbf 1^\top w|)-3\sigma(w)\right].}
$$
Indeed $b-Sg$ must belong to the compact convex set of $3(H(x_i))_i$ plus a common offset in $[-\delta,\delta]$ and a noise box of radius $\delta$. Compactness of the value set follows from bounded gradients, bounded values and exact finite interpolation. Its support after adding the offsets is precisely the two subtracted terms. For a ball of possible gradients of radius $\rho$ the attainable residual set for $b$ gains the support term $\rho\|S^\top w\|$. Separation proves the formula, because directions with $S^\top w=0$ already satisfy the inequality by transcript feasibility.

Any positive lower bound on the displayed objective at a specific $w$ is a valid margin for displacement $S^\top w$. A feasible partial coupling and its matrix certificate suffice to bound $\sigma(w)$ from above. The two mass vectors can independently be nonnegative on every site and one can charge their summed mass in place of $\|w\|_1$. Their difference is $w$, overlapping masses cannot help, and disjoint masses achieve the original expression. This gives a joint convex optimization with no sign enumeration. The result decides strict descent for the original class and lower-bounds the guaranteed decrease by one eighth of the squared minimum norm, by projecting zero onto $\mathcal G$ and stepping by minus one fourth of the projected vector. It does not claim this quantitative decrease is optimal.

## Two-dimensional check with both signs repeated

Take unit masses, with sites and a feasible partial coupling
$$
 X=\tfrac1{32}\begin{pmatrix}22&2\\5&18\end{pmatrix},\qquad
 Y=\tfrac1{32}\begin{pmatrix}16&12\\12&4\end{pmatrix},\qquad
 R=\begin{pmatrix}1/2&1/2\\1/2&1/4\end{pmatrix}.
$$
Here $C=\tfrac1{16}\left(\begin{smallmatrix}8&-6\\-6&11\end{smallmatrix}\right)\succ0$ and $D=C/2$, so the coupling bounds support by $19/128$. For the reverse bound choose $P=I/2$ and $\eta=\xi=(1/16,0)$. The function from the partial transport proof has values $5/32,5/32$ at the two positive sites and $1/8,5/128$ at the two negative sites, attaining $19/128$. Every extremizer must have gradient matrix $P=I/2$ at the positive sites by the strict concavity of $\Phi(\cdot,R)$. A single ridge cannot attain this value. Moreover
$$
 X^\top X-Y^\top Y=\tfrac1{1024}\begin{pmatrix}109&-106\\-106&168\end{pmatrix}\succ0
$$
so the best normalized quadratic gives only $277/2048$, short by $27/2048$. All sites lie in the ball and can be embedded in dimension eight with four readings.
