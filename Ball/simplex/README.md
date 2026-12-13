# Which simplices have quadratic worst-case extrapolation everywhere?

[Guaranteed descent](step.md) · [Corrected implementation](certified.py) · [Last-block rule](block.md) · [All-site test](alternate.md) · [Extremizers](extremizer.md) · [Gradient support](transport.md) · [Complexity](complexity.md) · [Fixed-factor hardness](cubic.md) · [Audit](cubic_audit.md)

The [general audit](alternate_audit.md) gives an exact partial-coupling formula for arbitrary signed masses with a known stationary point. The [detection theorem](../stall/thresholds.md) gives the sharp gap thresholds for one reading and for two or more. [Two-call success probability](two_stop.md) · [Three-call contraction and fixed errors](stall_audit.md).

**Candidate theorem.** For a simplex, the worst error in affine interpolation or extrapolation over functions with Lipschitz gradient is attained by a quadratic at **every** target exactly when all **dihedral angles** are at most $90^\circ$. Requiring only that edge pairs at each vertex form nonobtuse angles misses a three-dimensional obstruction. We give a rational tetrahedron, a pointwise test with a constructive quantitative converse, and a short maximum principle for the all-target statement.

The reference is Cao, Wen and Yuan, [*The Error in Multivariate Linear Extrapolation with Applications to Derivative-Free Optimization*, arXiv v3](https://arxiv.org/pdf/2307.00358v3), especially [Theorem 5.1](https://arxiv.org/pdf/2307.00358v3#page=15) and [Conjecture 1, equation (55)](https://arxiv.org/pdf/2307.00358v3#page=34). The counterexample below contradicts part 1 **as formulated in that version**. The characterization implies part 2. The [journal record](https://doi.org/10.1080/10556788.2026.2678174) is distinct from the version used for statement numbers.

The paper already gives the positive-coefficient sufficiency test. The abstract relationship between quadratic equality and a coupling with two projected mean constraints is covered by Ciosmak's [second-order Beckmann results](https://arxiv.org/pdf/2502.05683), especially Propositions 3.7 and 3.18 and Theorem 3.13. See also [Bołbotowski and Bouchitté on Hessian duality](https://arxiv.org/abs/2412.00516). The proofs below are finite-dimensional. They identify the geometry of a simplex and provide an explicit function when the quadratic formula fails. No priority claim is made.

## 1. A signed interpolation test

Let $y_1,\ldots,y_{n+1}$ be affinely independent in $\mathbb R^n$, $x$ a target, and $d_i$ its barycentric coordinates. Give the target weight $-1$. Denote by $I$ the positive sample indices with masses $p_i=d_i$, and by $J$ the negative sample indices together with index $0$ for $y_0=x$, with masses $b_j=-d_j$ and $b_0=1$. Omit zero masses. The two lists have the same total mass and first moment. The error of the affine interpolant at $x$ is
$$
 \mathcal E(f)=\sum_{i\in I}p_i f(y_i)-\sum_{j\in J} b_j f(y_j).
$$
Maximizing this signed error or its absolute value gives the same answer by symmetry. Assume $\operatorname{Lip}(\nabla f)\le\nu$, with $\nu>0$.

Let $Y$ have rows $(y_i-x)^\top$ for all sample vertices, $D=\operatorname{diag}(d)$ and $G=Y^\top D Y$. Write $P_\pm$ for orthonormal eigenvector bases of the positive and negative spectral spaces of $G$. The best quadratic value is
$$ Z_{\rm quad}=\tfrac{\nu}{2}\|G\|_*,$$
by the spectral theorem, attained by $f_Q(y)=\frac\nu2(\|P_+^\top(y-x)\|^2-\|P_-^\top(y-x)\|^2)$. If $x$ is a vertex both errors vanish, so assume otherwise.

Write $z_i=P_-^\top(y_i-x)$ and $w_i=P_+^\top(y_i-x)$. The $z_j,\ j\in J$, form an affine simplex. Define $\mu_{ij}/p_i$ as the barycentric coordinates of $z_i$ in this simplex. These are precisely the coefficients of the referenced Theorem 5.1 since $z_0=0$ and the remaining rows of the negative list form a basis.

To verify this, $Y$ is injective as a map on vectors and its range is the hyperplane orthogonal to $d$. This hyperplane is $D$-orthogonal to the all-ones vector on which the form is positive, since $\sum d_i=1$. The inertia of $G$ therefore has $|I|-1$ positive, $|J|-1$ negative and as many zero eigenvalues as zero sample weights. If a nonzero vector in the negative spectral space vanished against all negative sample rows, its $G$-form would be nonnegative, a contradiction. This proves the basis assertion. On the span of the active differences $y_i-x$, $G$ has no kernel by dimension count.

By definition,
$$
 \sum_j\mu_{ij}=p_i,\qquad \sum_j\mu_{ij}z_j=p_i z_i .
$$
Matching the first moments, then the mixed moments using $P_+^\top G P_-=0$, gives
$$
 \sum_i\mu_{ij}=b_j,\qquad \sum_i\mu_{ij}w_i=b_j w_j .
$$
For the second identity, multiply the row-coordinate equation by $w_i$, sum over $i$ and use the basis $z_j,\ j\ne0$. The target column follows by the row sums. The same argument without $w_i$ proves the first.

**Pointwise equivalence.** The sharp error equals $Z_{\rm quad}$ if and only if all $\mu_{ij}\ge0$.

For sufficiency put $\phi=(f/\nu+\|\,\cdot-x\|^2/2)/2$. This function is convex and 1-smooth. For $g_i=\nabla\phi(y_i)$ the smooth convex interpolation inequality gives
$$
 \phi(y_i)-\phi(y_j)
 \le g_i^\top(y_i-y_j)-\tfrac12\|g_i-g_j\|^2 .
$$
Sum with the nonnegative weights $\mu_{ij}$. The right side is concave in the list of gradients. It is stationary at $g_i=P_+w_i$ on both lists. Indeed the gradient for a positive row is the weighted sum of the negative projections of $y_i-y_j$, and that for a negative column is the weighted sum of the positive projections. Both vanish by the identities above. At these gradients $f_Q$ also attains every pair inequality with equality. This proves sufficiency.

For necessity let $C=\operatorname{conv}\{z_j:j\in J\}$. Add to $f_Q$ the function $\nu\,\operatorname{dist}^2(P_-^\top(y-x),C)$. On the negative space the new gradient is $\nu(z-2\Pi_C z)$, which is $\nu$-Lipschitz by firm nonexpansiveness of Euclidean projection. The other spaces are unchanged and orthogonal. This admissible function gives
$$
 \sup_f\mathcal E(f)-Z_{\rm quad}
 \ \ge\ \nu\sum_{i\in I}p_i\operatorname{dist}^2(z_i,C).
$$
The right side is positive exactly when some $\mu_{ij}$ is negative. This also gives a concrete way to falsify a proposed quadratic error bound.

## 2. A strictly acute-faced counterexample

Take rows
$$
 y_1=(1/2,1,1),\quad y_2=(1/2,-1,-1),\quad
 y_3=(-1/2,1,-1),\quad y_4=(-1/2,-1,1)
$$
and $d=(31,-5,31,31)/88$. The target is $x=(-9/44,9/22,9/22)$. Every triangular face has squared side lengths $5,5,8$, so **every pair of distinct edges from one vertex has strictly positive dot product**. Yet $G$ has its single negative eigenvalue $-31/176$ in direction $v=(3,-2,-2)$, and
$$
 v^\top(y_1-x)=-1/4,\qquad v^\top(y_2-x)=31/4.
$$
It follows that $\mu_{12}=(31/88)(-1/4)/(31/4)=-1/88$. Sorting the vertices only permutes the indices. Already the single addition $\nu[-v^\top(y-x)]_+^2/17$ to $f_Q$ gains $31\nu/(88\cdot16\cdot17)>0$. The [exact extremizer](extremizer.md) gives a larger improvement. See the [fraction checker](example.py).

## 3. A maximum principle for all targets

Let $h_i$ denote the constant gradient of barycentric coordinate $i$, put $H=[h_1\ \cdots\ h_{n+1}]$ and $L=H^\top H$. Each $h_i$ points normally into the simplex from the opposite facet, so the nonobtuse dihedral condition is precisely $L_{ij}\le0$ for $i\ne j$. Then $L$ is a connected graph Laplacian since $H\mathbf1=0$ and $\ker H=\operatorname{span}\{\mathbf1\}$.

The identities $H Y=I$ and $Y H=I-\mathbf1d^\top$ yield $H^\top G=DY$. If $\Lambda_-$ is the negative diagonal matrix of eigenvalues, then
$$
 L Y P_-=D Y P_- \Lambda_-^{-1}.
$$
This holds even if some barycentric coordinates vanish. If the negative list consists of the target alone the sign claim is immediate. Otherwise prescribe arbitrary numbers in $[0,1]$ on the negative sample indices. Choose $v$ so that $Y P_-v$ takes these values there, using the basis already proved. For $t\ge0$ set
$$
 u(t)=Y P_- \exp(t\Lambda_-^{-1})v .
$$
Then $D u'=L u$ and $u(t)\to0$. Also $d^\top u(t)=0$.

All entries lie in $[0,1]$ for every $t$. Indeed a larger maximum or negative minimum is attained at finite time. At an interior time the derivative vanishes at the extremizing row. The Laplacian equation forces every neighbor to attain the same extremum. By connectivity this would give a constant vector, impossible since $d^\top u=0$. At time zero the extremum cannot be in a negative row by prescription. At a positive row the right derivative at a maximum is nonpositive, while the Laplacian is nonnegative, so again every neighbor attains the maximum. The minimum case reverses both signs. At a zero row $Lu$ is zero directly. Propagation reaches a prescribed negative row, a contradiction.

The map sending the prescribed numbers to the positive entries at time zero therefore preserves the unit cube. Its matrix has entries $\mu_{ij}/p_i$ for $j\ne0$, so testing coordinate vectors and the all-ones vector proves nonnegativity both there and in the target column. This proves sufficiency for every target.

## 4. Why the dihedral condition is necessary

Suppose $L_{ij}>0$ for distinct $i,j$. Set $d_j=-\epsilon$ and distribute $1+\epsilon$ in fixed positive proportions over the other vertices. Then $P_+$ tends in subspace to the tangent plane of the facet opposite $j$ as $\epsilon\downarrow0$. Indeed at zero $G$ is the positive covariance on that facet with only its normal in the kernel. For positive small $\epsilon$ the column identities in Section 1 make $\mu_{ij}/\epsilon$ the barycentric coefficient of projected $y_j$ relative to the other projected vertices in that plane. In the limit it is the $i$th coordinate of the orthogonal foot
$$
 y_j-h_j/\|h_j\|^2,\qquad
 \lim_{\epsilon\downarrow0}\frac{\mu_{ij}}\epsilon=-L_{ij}/L_{jj}<0 .
$$
These coordinates depend continuously on the target here, so failure occurs on an open set.

Finally the nonobtuse dihedral condition implies the edge-pair condition in (55). For distinct $i,j$, the vector $w=Y(y_j-y_i)$ satisfies $Lw=\mathbf e_j-\mathbf e_i$. A Laplacian minimum must include $i$, by the same neighbor argument. Thus $w_k-w_i=(y_k-y_i)^\top(y_j-y_i)\ge0$ for all $k$. By contraposition an obtuse edge pair forces a positive off-diagonal entry and hence a set of failures. This proves the second part of the cited conjecture.
