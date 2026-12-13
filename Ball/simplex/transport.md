# The sharp error as a strictly convex transport problem

[Main theorem and notation](README.md) · [Constructing an extremizer](extremizer.md) · [Gradient at any point](#gradient-at-any-point) · [Vertex classification](#gradient-at-a-sample-vertex)

For any target, even when no quadratic is extremal, the exact scalar error is the minimum of a strictly convex function of a coupling. The coupling is unique. Allowing signed entries recovers the quadratic answer and gives an exact formula for the loss from restricting the function class to quadratics.

## The active points

Use the signed weights of the [main theorem](README.md), including the target with weight $-1$. Discard zero weights. At a sample vertex the value error is zero, so assume the target differs from every vertex. Center both lists at their common weighted barycenter. Write $x_i$ for the centered positive sites with masses $p_i$, and $y_j$ for the centered negative sites with masses $b_j$, including the target. Thus
$$
\sum_i p_i=\sum_j b_j=M,\qquad
\sum_i p_i x_i=\sum_j b_j y_j=0.
$$
There are $r$ positive sites and $s$ negative sites. The $m=r+s$ sites form an affine circuit, meaning that they are affinely dependent and every proper subset is affinely independent. Indeed, the active sample vertices are independent in the affine sense and the target uses each with a nonzero coefficient. Hence the unique affine relation up to scale has coefficient vector $w=(p,-b)$.

Work in orthonormal coordinates on their span, of dimension $q=m-2$. Restriction and extension by orthogonal projection preserve the admissible gradient Lipschitz bound. Define
$$
A=\sum_i p_i x_i x_i^\top,\qquad D=\sum_j b_j y_j y_j^\top,\qquad G=A-D .
$$
The matrix $G$ agrees with the main theorem's matrix on this span, since translating a signed sum with zero mass and first moment leaves its second moment unchanged. Let $B$ have rows $p_i x_i^\top$ followed by $-b_j y_j^\top$. Its columns span
$$
\mathcal H=\{\mathbf1_I,\mathbf1_J\}^\perp\subset\mathbb R^m,
$$
where the two vectors indicate the two groups. Centering proves inclusion, and both spaces have dimension $q$.

## Exact value

Let $\Pi$ consist of nonnegative $r\times s$ matrices $\pi$ with row sums $p$ and column sums $b$. Here $L_\pi$ is the bipartite graph Laplacian of a coupling, distinct from the Gram matrix of barycentric gradients in the main proof. Set
$$
L_\pi=\begin{pmatrix}\operatorname{diag}(p)&-\pi\\
-\pi^\top&\operatorname{diag}(b)\end{pmatrix},\qquad
F(\pi)=
\begin{cases}
\operatorname{tr}(B^\top L_\pi^\dagger B), & \text{connected support},\\
+\infty,&\text{otherwise}.
\end{cases}
$$
Then the sharp absolute error for $\operatorname{Lip}(\nabla f)\le\nu$ on the whole space is
$$
\boxed{Z=\nu\left(\min_{\pi\in\Pi} F(\pi)-\tfrac12\operatorname{tr}(A+D)\right).}
$$
There are $(r-1)(s-1)$ free coupling entries before the inequalities. The disconnected case needs the explicit infinite cost. Evaluating the Moore–Penrose inverse alone there would silently discard incompatible constraints.

**Duality and reduction.** Apply Bołbotowski and Bouchitté, [*Kantorovich–Rubinstein duality theory for the Hessian*, Theorem 1.1(i), equations (1.7) and (1.9)–(1.12)](https://arxiv.org/pdf/2412.00516#page=4), to the negative and positive measures divided by $M$, in that order. These are finite second-moment probabilities with common barycenter. The theorem identifies the signed supremum for unit Lipschitz gradient with an attained minimum over triples. The third point has conditional mean equal to each of the first two points given that point. The cost is half the sum of the two squared distances to the third point. Sign symmetry handles absolute error. Scaling the probabilities back to masses and multiplying by $\nu$ gives the stated normalization.

Conditional on the two sites, replace the third point by its mean $z_{ij}$. This preserves the constraints and strictly lowers cost whenever conditional variance is positive. Thus one minimizes
$$
\sum_{ij}\pi_{ij}\|z_{ij}\|^2-\tfrac12\operatorname{tr}(A+D)
\quad\text{subject to}\quad
\sum_j\pi_{ij}z_{ij}=p_i x_i,\qquad
\sum_i\pi_{ij}z_{ij}=b_j y_j.
$$
The objective follows by expanding the squared distances and using both constraints. Entries with zero mass play no role. A disconnected support would give a separate affine relation on each component, since the margins balance mass and the displayed constraints balance moments. The circuit property rules this out. The independent coupling $\pi=pb^\top/M$ is feasible with $z_{ij}=x_i+y_j$.

For connected support, solve $L_\pi V=B$ with $V=L_\pi^\dagger B$. Its rows are potentials $U_i^\top$ and $-W_j^\top$. Then $z_{ij}=U_i+W_j$ satisfies both constraints. For any other feasible array, the difference has zero weighted sums on every row and column, so its weighted inner product with $U_i+W_j$ vanishes. The minimum squared norm is therefore $\operatorname{tr}(V^\top L_\pi V)=F(\pi)$ and the minimizing array is unique on the support.

## Why the coupling is unique

Set $K_\pi=L_\pi-ww^\top/M$. It annihilates both group indicators. For connected support, $K_\pi$ is positive definite on $\mathcal H$. Indeed $L_\pi\mathbf1_I=w$ and $\mathbf1_I^\top L_\pi\mathbf1_I=M$, so
$$
u^\top K_\pi u=\min_t (u-t\mathbf1_I)^\top L_\pi(u-t\mathbf1_I).
$$
The only possible zero vectors for this form are constant on each of the two groups. Furthermore $w^\top V=\mathbf1_I^\top B=0$, so $K_\pi V=B$. From now on all inverses of $K$ act on $\mathcal H$ and vanish on its orthogonal complement. Thus
$$
F(\pi)=\operatorname{tr}(B^\top K_\pi^{-1} B).
$$
This formula extends to **signed** matrices with the same margins as long as $K_\pi$ remains positive definite on $\mathcal H$. It is an algebraic extension only. Such a signed matrix need not define a transport plan.

For a perturbation $\delta$ with zero row and column sums, let $T=\left(\begin{smallmatrix}0&-\delta\\-\delta^\top&0\end{smallmatrix}\right)$ and $R=K_\pi^{-1}B$. Differentiating the inverse twice gives
$$
D^2F(\pi)[\delta,\delta]
=2\|K_\pi^{-1/2}TR\|_F^2 .
$$
The columns of $R$ span $\mathcal H$ and $T$ vanishes on $\mathcal H^\perp$. Hence this is strictly positive for $\delta\ne0$. The domain is convex by the positive definiteness condition. In particular the optimal coupling, and hence the optimal three-point plan, is unique. This conclusion uses the circuit rank. It does not establish uniqueness of an extremizing function or of a tensor-valued Beckmann minimizer. Compare [Bołbotowski and Bouchitté, Remark 4.2](https://arxiv.org/pdf/2412.00516#page=26) for general nonuniqueness.

One can quantify the curvature. Write $\sigma=\sigma_{\min}(B)>0$ and $\Lambda=\max_i p_i+\max_j b_j$. The two diagonal blocks of $K_\pi$ are $\operatorname{diag}(p)-pp^\top/M$ and $\operatorname{diag}(b)-bb^\top/M$. Positivity bounds the off-diagonal quadratic term by twice the geometric mean of the two diagonal terms. Consequently $\|K_\pi\|_{\rm op}\le\Lambda$ even on the signed domain. Since $\sigma_{\min}(R)\ge\sigma/\Lambda$ and $\|T\|_F^2=2\|\delta\|_F^2$, the Hessian is bounded below by $4\sigma^2\|\delta\|_F^2/\Lambda^3$. This bound can deteriorate as a site weight goes to zero.

## Signed minimizer and exact excess

Let $Q_\pm$ be the orthogonal projectors onto the positive and negative eigenspaces of $G$ on the active span. The [projected barycentric identities](README.md) give a unique signed matrix $\mu$ with the stated margins satisfying
$$
\sum_j\mu_{ij} Q_-y_j=p_iQ_-x_i,\qquad
\sum_i\mu_{ij} Q_+x_i=b_jQ_+y_j.
$$
The target column is included. This is the finite simplex version of the two projected mean constraints in Ciosmak, [*Localisation for the second-order Beckmann problem*, Proposition 3.7, Theorem 3.13 and Proposition 3.18](https://link.springer.com/article/10.1007/s00526-026-03466-3). No absolute continuity or decomposition of measures into leaves is needed here.

Form $V_0$ with rows $(Q_+x_i)^\top$ and $-(Q_-y_j)^\top$. The identities give $L_\mu V_0=B$ and centering gives $w^\top V_0=0$. Therefore $K_\mu V_0=B$ and
$$
V_0^\top K_\mu V_0=V_0^\top B
=Q_+A+Q_-D
=E,\qquad E=\tfrac12(A+D+|G|),
$$
where $|G|=(G^2)^{1/2}$. The matrix $E$ is positive definite because $A+D$ is positive definite on the active span. Thus the projections of the $q$ columns of $V_0$ onto $\mathcal H$ form a basis and $K_\mu$ is positive definite there. On this basis and on $\mathcal H^\perp$ one can verify $K_\mu=B E^{-1} B^\top$. Reading the off-diagonal block gives a symmetric sign test
$$
\boxed{\mu_{ij}=p_i b_j\left(M^{-1}+x_i^\top E^{-1}y_j\right).}
$$
Centering at the common barycenter is essential in this formula.

For every matrix with the same margins, $\operatorname{tr}(V_0^\top K_\pi V_0)=\operatorname{tr} E$ since $\|Q_+x_i+Q_-y_j\|^2$ splits into a row term and a column term. Completing the square on $\mathcal H$ therefore yields
$$
F(\pi)-\operatorname{tr} E
=\|K_\pi^{-1/2}(B-L_\pi V_0)\|_F^2 .
$$
This proves that $\mu$ uniquely minimizes the signed extension. Subtracting the quadratic optimum $Z_{\rm quad}=\nu\|G\|_*/2$ gives
$$
\boxed{\displaystyle
\frac{Z-Z_{\rm quad}}{\nu}
=\min_{\pi\in\Pi,\ \mathrm{connected}}
\|K_\pi^{-1/2}(B-L_\pi V_0)\|_F^2
\ \ge\ \frac{2\sigma^2}{\Lambda^3}\operatorname{dist}_F(\mu,\Pi)^2 .}
$$
The inequality follows by integrating the Hessian bound on the segment from $\mu$ to the optimum. In particular a negative entry forces strictly positive excess. When $\mu\ge0$, it is already feasible and connected by the projected mean identities, so the excess is zero.

## Gradient at any point

Consider [Cao, Wen and Yuan, equation (56)](https://arxiv.org/pdf/2307.00358v3#page=34). Let $a$ be any evaluation point and $v$ any direction. The quantity
$$
h_a(v)=\sup_f v^\top(\nabla\widehat f-\nabla f(a))
$$
determines the worst Euclidean norm as $\max_{\|v\|=1}h_a(v)$. The following is a strictly convex **inner** minimization for each direction. The outer sphere maximization remains.

For $v=0$ the support is zero. Otherwise translate $a$ to the origin. For each sample site $u_k$ relative to $a$, let $\alpha_k=\nabla\ell_k^\top v$, with $\ell_k$ the corresponding barycentric function. Drop zero coefficients and any site $u_k=0$. The remaining sites are affinely independent and $\sum_k\alpha_k u_k=v$. Relabel them $x_i,y_j$ with coefficients $p_i>0,-b_j<0$ respectively. Here the sites stay relative to $a$, the two totals can differ, and one list can be empty. Define $B$ again by stacking $p_i x_i^\top$ and $-b_j y_j^\top$. Define
$$
\mathcal P=\{\pi\ge0:\ \pi\mathbf1\le p,\ \pi^\top\mathbf1\le b\},\qquad
S_\pi=\begin{pmatrix}\operatorname{diag}(p)&-\pi\\
-\pi^\top&\operatorname{diag}(b)\end{pmatrix}.
$$
Then
$$
\boxed{\displaystyle
\frac{h_a(v)}{\nu}=
\min_{\pi\in\mathcal P,\ S_\pi\succ0}
\operatorname{tr}(B^\top S_\pi^{-1} B)
-\frac12\sum_k|\alpha_k|\|u_k\|^2 .}
$$

**Proof by a finite difference.** Use masses $\alpha_k$ at $u_k$, an additional positive mass $p_0=1/t-\sum_k\alpha_k$ at $0$, and a negative mass $-1/t$ at $tv$, for sufficiently small $t>0$. The two sides balance in mass and first moment. Their signed functional is
$$
\sum_k\alpha_k(f(u_k)-f(0))-\frac{f(tv)-f(0)}{t}.
$$
It differs from the directional gradient error by at most $\nu t\|v\|^2/2$ uniformly over the function class. Apply the three-point duality and finite reduction above. Centering was convenient for the circuit argument but the energy reduction by expansion holds in any translated frame.

The couplings away from the two extra points are exactly $\pi\in\mathcal P$. The unused row masses go to $tv$, the unused column masses come from $0$, and the edge from $0$ to $tv$ carries $1/t-\sum_i p_i+\sum_{ij}\pi_{ij}>0$. Any disconnected component away from these two points would supply an affine dependence among the retained sample sites if it balanced both moments. Thus every finite-cost coupling is connected.

Fix the potential at $tv$ to be zero, which removes its row and column from the Laplacian system. The remaining right-hand side stacks $B$ and a zero row. Eliminating the row at $0$ gives the Schur complement
$$
S_\pi-gg^\top/p_0,\qquad
g=\binom{0}{b-\pi^\top\mathbf1}.
$$
The squared norm term of the cost is therefore $\operatorname{tr}\big(B^\top(S_\pi-gg^\top/p_0)^{-1}B\big)$ when the complement is positive definite. It is at least the proposed limiting term, and converges to it for each fixed $\pi$ with $S_\pi\succ0$. The additional second-moment subtraction is $t\|v\|^2/2$. A lower bound by the limiting infimum and an upper bound using any fixed admissible $\pi$ prove the formula.

**Attainment and uniqueness.** The choice $\pi=0$ is feasible. Each $S_\pi$ is a graph Laplacian plus the diagonal of unused masses. If a limit of such matrices is singular, some component has no unused mass. Its indicator $u$ satisfies $u^\top B\ne0$, since mass balance together with zero moment would contradict affine independence. Along any approaching sequence of positive definite matrices $S$, the cost is at least $\|u^\top B\|^2/(u^\top S u)$ and diverges. Compactness of $\mathcal P$ proves attainment. Finally $B$ has rank at least its number of rows minus one, by affine independence. A zero Hessian direction would require $T S_\pi^{-1}B=0$ for the off-diagonal perturbation matrix $T$ above. This would give $\operatorname{rank}T\le1$, whereas any nonzero perturbation gives $\operatorname{rank}T=2\operatorname{rank}\delta\ge2$. Thus the minimizer is unique.

**Regular simplex center.** At the center of a regular simplex of radius $R$ in dimension $n$, put $m=n+1$ and $\eta=m\bmod 2$. Then
$$
\sup_f\|\nabla\widehat f-\nabla f(a)\|=\frac{\nu R\sqrt n}{2}\sqrt{1-\eta^2/m^2}>\frac{\nu R\sqrt{n-1}}{2}\ge\sup_{\rm quadratics}\|\nabla\widehat f-\nabla f(a)\|.
$$
Indeed $u_i^\top u_j=-R^2/n$ for distinct sites. The cone $K$ generated by offsets with $\alpha_i<0$ contains them and projects positive offsets to zero. Thus $f(a+z)=\nu(\operatorname{dist}(z,K)^2-\|z\|^2/2)$ attains the Taylor bound $h_a(v)=\nu R^2\sum_i|\alpha_i|/2$ with admissible gradient by firm nonexpansiveness. Since $\nabla\ell_i=n u_i/(mR^2)$ and $\|\sum s_i u_i\|^2=R^2(m^2-(\sum s_i)^2)/n$ for signs $s_i$, maximizing gives the formula. For unit $v$, $\sum\alpha_i=0$ and $\sum\alpha_i^2=n/(mR^2)$, so quadratic support is $\nu\|H\|_*/2\le\nu\sqrt n\|H\|_F/2$ with $H=\sum\alpha_i u_i u_i^\top$ and $\|H\|_F^2=R^2(n-1)/n$.

## Gradient at a sample vertex

**For any fixed sample vertex $a$, quadratics generate the entire gradient-error body at $a$ if and only if the simplex has nonobtuse dihedral angles.** In that case, let $C$ be the square matrix of edges from $a$ to its other vertices. For $v\in\mathbb R^n$ the exact support function is
$$
\boxed{\displaystyle
\sup_f v^\top(\nabla\widehat f-\nabla f(a))
=\frac{\nu}{2}\|C\operatorname{diag}(C^{-1}v)C^\top\|_*.}
$$
Indeed the target $a+tv$ has barycentric weights $tC^{-1}v$ at the other vertices. Its signed second moment about the target is $t C\operatorname{diag}(C^{-1}v)C^\top-t^2vv^\top$. Apply the [all-target theorem](README.md) and divide by $t>0$. Uniformly in $f$, the resulting signed error differs from the directional gradient error by at most $\nu t\|v\|^2/2$ by Taylor's inequality. Taking $t\downarrow0$ proves the formula.

The same support is attained by quadratic functions, choosing a Hessian equal to $\nu$ times the spectral sign of the matrix inside the norm. Their gradient errors form a compact convex set, the linear image of the symmetric operator-norm ball. Equality of support functions therefore places every admissible gradient error in that set. For orthogonal edges $c_i$ the worst Euclidean norm is $\nu(\sum_i\|c_i\|^2)^{1/2}/2$.

**Converse.** Write $h_i=\nabla\ell_i$. Suppose $h_i^\top h_j>0$ for two distinct vertices. Interchange them if necessary so that $j$ differs from $a$. Choose edge coefficients $\alpha_j=\epsilon>0$ and $\alpha_k=-1$ for every other nonbase vertex, and take $v=C\alpha$. Let $Q$ project onto the negative eigenspace of $H=C\operatorname{diag}(\alpha)C^\top$. As $\epsilon\downarrow0$ this projector converges to the projector onto the direction space of the facet opposite $j$, since at zero $H$ has rank $n-1$ and is negative definite on that space. The orthogonal foot of vertex $j$ on that facet has barycentric coordinate $-h_i^\top h_j/\|h_j\|^2<0$ at $i$, even if $i$ is the base vertex. Thus for all sufficiently small positive $\epsilon$,
$$
Qc_j\notin K=\operatorname{conv}\big(\{0\}\cup\{Qc_k:k\ne j\}\big).
$$
Indeed the foot is a positive distance from the facet simplex at the limit, and each projected vertex varies continuously.

To the optimal quadratic with Hessian $\nu(I-2Q)$ add $\nu\operatorname{dist}(Q(u-a),K)^2$. The combined gradient on the negative space is, up to translation and scaling, $z\mapsto z-2P_Kz$ with $P_K$ the Euclidean projection. This is nonexpansive by firm nonexpansiveness of $P_K$, and the orthogonal complement still has Hessian $\nu I$. The added term and its gradient vanish at $a$, and the term vanishes at all vertices except $j$. The directional support therefore exceeds the best quadratic value by at least $\nu\epsilon\operatorname{dist}(Qc_j,K)^2>0$. This proves failure in some direction at every vertex. It alone does not imply a strict increase of the largest Euclidean norm over directions.
