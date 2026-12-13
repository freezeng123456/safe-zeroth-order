# The safest decrease available from a simplex of readings

Suppose the available sites are $0$ and the independent columns of $A$, lying in the unit ball. Use orthonormal coordinates in their span so $A$ is square. Let $y$ be the column of paid reports, with zero reported at the origin. The errors are bounded by $\delta$ at every site including the origin. Require nonobtuse **dihedral** angles, verifiable by nonpositive off-diagonals of the Gram matrix of the barycentric gradients. This includes orthogonal frames of arbitrary lengths and the tilted first frames in the [finite feedback algorithm](../feedback_finite/noise.md). For the latter $A^\top A$ has two eigenspaces, the common direction and its orthogonal complement. The common eigenvalue is larger, so the inverse Gram matrix has nonpositive off-diagonals and positive row sums.

The statements here are deterministic after receiving the data. They apply to any feasible error history. They concern what can be certified using these sites alone, even if a solver has other readings it does not use in the certificate. Let $x=At$ and
$$
 Z=xx^\top-A\operatorname{diag}(t)A^\top,\qquad
 \Phi(x)=y^\top t+\delta(\|t\|_1+|\mathbf1^\top t|)
             +\tfrac54\operatorname{tr}Z+\tfrac34\|Z\|_* .
$$
The norm is the sum of absolute eigenvalues.

## Exact information in a fixed transcript

For functions with curvature between 1 and 4, **every** compatible objective satisfies
$$ f(x)-f(0)\le\Phi(x). $$
This follows by subtracting $5\|x\|^2/4$, using the [sharp interpolation formula](README.md) with gradient Lipschitz constant $3/2$ and taking the worst compatible values at the sites. The origin contribution is $|\mathbf1^\top t|$ because the quantity of interest subtracts the true initial value. In the class without a minimizer-radius constraint the inequality is exact for each $x$. Indeed choose any
$$
 I\preceq H\preceq4I,\qquad |e_i|,|e_0|\le\delta,\qquad
 g=A^{-\top}[y+e-e_0\mathbf1-\tfrac12\operatorname{diag}(A^\top H A)] .
$$
The objective $e_0+g^\top x+x^\top Hx/2$ fits the reports. The $e$ here are clean values minus reported values. Maximizing its change over $H,e,e_0$ gives exactly $\Phi$. For a subspace extend the quadratic with the identity on the orthogonal complement and no additional linear term.

It follows that $\Phi$ is 1-strongly convex and has a unique unconstrained minimizer $x_*$. Its minimum is at most zero. There are two useful consequences **with the original unit-ball constraint on the true minimizer**.

1. If $\|x_*\|\le1$, the proposed output $x_*$ is exactly minimax for guaranteed improvement on the transcript, even against random output rules. Indeed $\Phi$ is a maximum of a compact family of quadratics parameterized affinely by a convex compact set. At $x_*$ the active gradients have zero in their convex hull, otherwise a separating direction decreases the maximum. A convex combination of active parameters therefore gives one admissible quadratic minimized at $x_*$ with change $\Phi(x_*)$. For this fixed quadratic no output can do better. It has its minimizer in the ball. In particular this applies if $-\min\Phi\le1/2$, by strong convexity. If $\|x_*\|>1$, interpolating between zero and $x_*$ to fit the radius is safe, with no exact optimality claim there.
2. A strict improvement can be guaranteed on all compatible objectives **if and only if** the following feasibility problem has no solution,
$$
 I\preceq H\preceq4I,\qquad |e_0|\le\delta,\qquad
 \left|e_0+\tfrac12(A^\top H A)_{ii}-y_i\right|\le\delta\quad\text{for all }i .
$$
A feasible matrix constructs a compatible quadratic minimized at zero. Conversely if $\Phi$ is minimized at zero, the active combination above provides exactly such a matrix. Otherwise a sufficiently short step toward its minimizer strictly decreases the upper bound. This is a criterion for using the given readings, independent of how any subsequent probes might be chosen.

The primal program is convex. For example $\frac54\operatorname{tr}Z+\frac34\|Z\|_*=\frac12\operatorname{tr}Z+\frac32\operatorname{tr}Z_+$. Represent the last trace by minimizing $\operatorname{tr}W$ over $W\succeq0$ and
$$ \begin{pmatrix}W+A\operatorname{diag}(t)A^\top&x\\x^\top&1\end{pmatrix}\succeq0 .$$
Any feasible proposed point can also be checked directly by evaluating the eigenvalues in $\Phi$. A poor numerical minimizer affects the size of the certified gain, while a negative upper bound still suffices for descent under exact arithmetic.

## An inexpensive step before solving a matrix problem

When $A$ is diagonal with positive entries $r_i$, possible initial gradient coordinates form a union of boxes indexed by the initial offset $e_0\in[-\delta,\delta]$. The interval at coordinate $i$ is
$$
 [ (y_i-\delta-e_0-2r_i^2)/r_i,\ (y_i+\delta-e_0-r_i^2/2)/r_i ] .
$$
Every such vector comes from a diagonal quadratic if one ignores the minimizer radius. Minimizing the squared norm of the coordinatewise nearest points over $e_0$ is a scalar convex piecewise quadratic problem. If the nearest vector $g_*$ is zero the feasibility test succeeds. Otherwise projection gives $g^\top g_*\ge\|g_*\|^2$ for all feasible gradients, so $-g_*/4$ is legal and guarantees decrease at least $\|g_*\|^2/8$. Legality uses that some compatible objective has minimizer in the unit ball, hence a gradient of norm at most 4 at zero. The feasible projected gradients for arbitrary objectives satisfy the intervals by Taylor bounds.

For a general independent frame one may relax the matrix test to independent Taylor bounds along each column. For any signed vector of coefficients $w$, a lower bound on $\langle-\nabla f(0),Aw\rangle$ is
$$
 m(w)=(1.25\operatorname{diag}(A^\top A)-y)^\top w-
 (.75\operatorname{diag}(A^\top A)+\delta\mathbf1)^\top |w|-\delta|\mathbf1^\top w|.
$$
If $m(w)>0$ the move $m(w)Aw/(4\|Aw\|^2)$ guarantees decrease $m(w)^2/(8\|Aw\|^2)$ and lies inside the ball. This is a cheap candidate. It can miss improvement when feasibility is obstructed by the common Hessian. In particular, at two equal-length probes with positive inner product, exact values at opposite Taylor extrema at a putative stationary point force the two directions into incompatible extreme eigenspaces. The matrix test detects this, even when both scalar intervals contain zero.

## Combining with an existing policy

When the [final-output guard](../feedback_finite/reserve.md) would return zero, apply a certified move using the first block instead. The final loss on every such record is at most that at zero. Thus both the pathwise safety and the expected gap guarantees survive with the same paid queries. An exact optimum cannot be moved away from on the model. When the matrix feasibility test succeeds, a solver would need additional information to guarantee any strict decrease using that first block alone.

## Computation and guard checks

Use [certified.py](certified.py) for new computations. The [original code](step.py) is preserved for the [frozen comparison](../feedback_finite/transfer/protocol.md) with analytically nonobtuse frames. Its global sign tolerance can accept a genuinely obtuse simplex with very unequal lengths. The [independent audit](step_audit.md) gives a counterexample at a true optimum, an example where the unconstrained answer is too long, and a general correction. The corrected code charges $.75D\|Z\|_*$ on every spectral candidate and also tests a signed Taylor move. Here $D$ is the sum over positive off-diagonal barycentric Gram entries times the corresponding squared edge lengths, each edge counted once. On arbitrary frames the corrected result provides an upper bound. The exact minimax claim above requires the nonobtuse hypothesis.

In the implementation a thin QR decomposition reduces the calculations to the span. For each trial Hessian and clean-value errors, the adversary's fitted quadratic has unconstrained optimum $x=-H^{-1}g$ with change $-g^\top H^{-1}g/2$. This is a lower bound on the relaxed game. It also lower-bounds the original game when $\|x\|\le1$. Maximize this concave dual by projected gradient ascent with backtracking, eigenvalue clipping and box clipping. At each iteration evaluate the primal change bound at the radially capped dual point and keep the best certified candidate. The point estimate is always compared to staying put. A wide numerical bracket and no move is inconclusive. The theoretical statements assume exact arithmetic. The implementation's cancellation cushion does not prove floating-point signs in close cases.

The [tests](certified_check.py) include both audit examples, unknown common offsets and 576 checks with mixed signs, unequal radii, tilted and obtuse geometry and squared hinges. For $A=.25[(1,0)^\top,(.6,.8)^\top]$ and $y=.25^2(.5,2)^\top$, independent scalar intervals allow stationarity. After eight iterations the minimax change lay numerically between $-.001638246220$ and $-.001638246021$. The corrected code returns zero in the audit counterexample. See the [test log](certified_check.log).

[First-block recovery](recover.py) uses no extra calls. In [two near-start examples](recover_v2.log) the 2,048-dimensional case improved from .000058475 to .000055996. The 4,096-dimensional case stayed put. A stationary quadratic fits the latter first block. A [last-block alternative](block.md) overcame both failures. An [exact arbitrary-site criterion](alternate.md) is available when the question is whether any strict move is possible.
