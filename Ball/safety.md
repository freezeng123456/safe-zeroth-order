# A sharp change in the price of protecting the starting point

[Model](README.md) · [Safe batch code](gate.py) · [Chord lemma](chords.md) · [One final validation](safe.md)

Write $k=\lfloor d/2\rfloor$, $\delta=c/\sqrt d$ and $a=d\delta=c\sqrt d$. Require $f(X)\le f(0)$ **on every run**, for every admissible function and error pattern. Denote the corresponding minimax expected gaps by $S_B$ for a single private batch and $S_A$ for adaptive private calls. Let $V_B$ denote the unrestricted batch value.

* If $a\to0$, then $S_B\to1.04$, the same limit as $V_B$.
* For every fixed $A$, $\limsup S_B<2$ uniformly over $a\le A$.
* If $1\ll a\ll d$, the improvement $2-S_B$ is $\exp[-\Theta(a)]$. In particular $S_B\to2$ whenever $a\to\infty$, by monotonicity.
* For $1\ll a\ll\sqrt d$, a **single final query chosen after the batch** gives limiting upper bound 1.04 with safety. With further feedback $\limsup S_A\le1.021519$. Thus a single adaptive confirmation changes the guaranteed improvement from vanishing to order one at the same call budget.

The lower bound allows arbitrary locations, clusters, duplicates, private randomness and nonlinear output maps. Its actual test objectives are anisotropic quadratics with **exact replies**. The competing functions that enforce safety need the whole smooth class. This result concerns a per-run promise. The [confidence-based rule](confidence.md) and [limits on directional designs](rays.md) show how this changes if a positive failure probability is allowed.

## 1. A safe rule at the same batch size

Take k orthonormal Haar directions $Q_i$ and $h=\min(1,\sqrt{8\delta/3})$ for positive error. At zero error one may take any $h=o(1/\sqrt d)$ in the asymptotics. Query $hQ_i$ and put
$$
 v_i=Y_i/h-5h/4,\qquad E=3h/4+2\delta/h,\qquad
 w_i=\operatorname{sign}(v_i)(|v_i|-E)_+ .
$$
Use $\beta=1+\theta$ from the [batch theorem](batch.md) at $s=k/d$. Return
$$
 X=\Pi_1(-\beta Qw/4).
$$
The true directional derivative $g_i=Q_i^\top\nabla f(0)$ lies in $[v_i-E,v_i+E]$ by the curvature interval, including the initial uncertainty. Thus $w_i g_i\ge w_i^2$ and $|w_i-g_i|\le2E$. Also $\|w\|\le4$. If projection changes the step it replaces $\beta$ by a number in $[1,\beta]$. Smoothness therefore gives
$$
 f(X)-f(0)\le-\beta(2-\beta)\|w\|^2/8 .\tag{1}
$$
This proves safety for every seed and any errors.

For $a=o(1)$ the distance to the ideal extrapolated projection is at most $\beta\sqrt k E/2=o(1)$, so the batch upper bound transfers by 8-Lipschitz continuity. The matching lower bound follows by relaxing safety. For the other ranges, if $\|\nabla f(0)\|\le1$ then strong convexity gives initial gap at most $1/2$. Otherwise
$$
 \mathbb E\|w\|^2\ge (k/d)\mathbb E(|Z|-2\sqrt d\,E)_+^2 ,
$$
where Z is one coordinate of a uniform sphere of radius $\sqrt d$. When $a=o(d)$ the threshold is $2\sqrt{6a}$ for positive a. This yields a positive uniform improvement on bounded a by convergence to a standard normal. For growing a, integrate the density proportional to $(1-z^2/d)^{(d-3)/2}$ over $[2\sqrt{6a}+1,2\sqrt{6a}+2]$. The normalizing factor stays bounded away from zero, and $\log(1-x)\ge-2x$ for $0\le x\le1/2$, so (1) guarantees improvement at least $\exp[-O(a)]$.

## 2. A smooth alternative explanation of a batch

Take a unit vector u and the objective
$$
 f_u(x)=\tfrac54\|x\|^2+\tfrac34(u^\top x)^2-4u^\top x .
$$
The minimizer is u and the starting gap is 2. Give the exact values at all sites, including zero. Fix one realized batch $x_0=0,x_1,\ldots,x_k$. Assume every nonzero chord $z=x_i-x_j$ satisfies $|u^\top z|\le\|z\|/2$. Suppose v obeys
$$
 |v^\top z|\le b\|z\|/\sqrt d\quad\text{on all chords},\qquad
 b=\sqrt a/32 .
$$
We claim every safe decision on this transcript obeys
$$
 \|X\|\le8\|u-v\|. \tag{2}
$$

Put $P=I-uu^\top$. The finite data $P x_i\mapsto -4v^\top x_i$ are $L_0$-Lipschitz with $L_0=5b/\sqrt d$ since $\|Pz\|\ge\sqrt3\|z\|/2$. The following elementary smoothing fact produces a function H on $u^\perp$ with 1-Lipschitz gradient, $H(0)=0$, $\nabla H(0)=0$ and
$$
 |H(Px_i)+4v^\top x_i|\le 10 L_0^2<\delta .
$$

To check it, extend the data by the minimum of the cones of slope $L_0$ centered on the finite data. Soft threshold this function at $8L_0^2$, giving a Lipschitz F zero on the radius $8L_0$ ball. Use the [Lasry–Lions envelopes](https://www.numdam.org/item/AIHPC_1993__10_3_289_0.pdf)
$$
 G(x)=\inf_y\{F(y)+\|x-y\|^2/4\},\qquad
 H(x)=\sup_y\{G(y)-\|x-y\|^2/2\}.
$$
Translation of the competitors preserves the Lipschitz bound and $F-L_0^2\le G\le F$, $G\le H\le G+L_0^2/2$. The optimizers lie within $4L_0$ and $2L_0$ respectively by comparison with $y=x$. Hence H is zero near zero. Further $G(x)-\|x\|^2/4$ is concave by expanding the square. Completing the square shows $H(x)-\|x\|^2/2$ is concave, since it is the partial supremum of the jointly concave function
$$
 [G(y)-\|y\|^2/4]-\|y-2x\|^2/4 .
$$
Also $H(x)+\|x\|^2/2$ is convex as a supremum of affine functions. These bounds imply a 1-Lipschitz gradient, for instance by mollifying, using the Hessian bounds and taking a locally uniform limit of the gradients.

Now use the compatible objective
$$
 \widetilde f(x)=\tfrac54\|x\|^2+\tfrac34(u^\top x)^2
                -4(u-v)^\top x+H(Px).
$$
It has curvature 4 along u and between $3/2$ and $7/2$ on the perpendicular space. Its gradient at zero has norm $4\|u-v\|$. If this exceeds one, (2) already follows from the unit output constraint. Otherwise its minimizer belongs to the unit ball by strong convexity. Bounded errors can give exactly the stated transcript. For this alternative objective, safety and strong convexity imply $\|X\|^2/2\le4\|u-v\|\|X\|$, proving (2).

The alternative may depend on the realized batch because the safety condition quantifies over every compatible objective and every run. For each fixed seed the alternative is a valid fixed function and its error rule can match the designated reports by clipping the true quadratic's values to the allowed intervals. The risk below is always evaluated on one objective $f_u$ fixed independently of private randomness.

The proof also works if safety is required almost surely separately for each fixed objective and causal error rule. For fixed u take a countable dense subset of restrictions to the ball of admissible objectives with value zero at zero. Such a subset exists by separability in the uniform norm. For each member precommit the oracle that clips the values of $f_u$ to the member's allowed intervals. Intersect the countably many probability-one sets of safe private tapes. At any tape in this intersection the alternative above has strict slack at all sites, so a sequence of approximating members gives exactly the same transcript and output. Safety passes to the uniform limit. This avoids interchanging uncountably many null sets.

## 3. Why arbitrary query layouts still fail

Sample u uniformly and independently of the batch. The event of a chord violating the condition of Section 2 has probability $O(d^2e^{-\Omega(d)})$ by a union bound conditional on the seed. To find v write $u=g/\|g\|$ for an independent standard Gaussian vector g. On $\|g\|\ge\sqrt d/2$, project g onto
$$
 K=\{z: |z^\top(x_i-x_j)|\le(b/2)\|x_i-x_j\|\text{ for all pairs}\}
$$
and divide by $\|g\|$ to obtain v. The [Gaussian chord bound](chords.md) gives $\mathbb E\operatorname{dist}(g,K)^2\le C(k+1)e^{-\Omega(b^2)}$. In particular this retains exponential decay even when $a$ grows much more slowly than $\log d$. The exceptional small Gaussian norm has exponentially small probability in d. By (2) and Cauchy–Schwarz, $\mathbb E\|X\|\le C'e^{-\Omega(a)}$ for $1\ll a\ll d$. Since $f_u(0)-f_u(X)\le4\|X\|$, averaging over u gives the required worst-case lower bound on $S_B$.

## 4. A final query changes the conclusion

Use $k-1$ calls for the ideal [single batch](batch.md) approximated by centered finite differences. The fraction tends to one half, so for $c=o(1)$ the worst expected gap is at most $1.04+o(1)$. Use the last call for the [segment safeguard](safe.md) to guarantee safety with cost at most $4\delta=o(1)$ in gap. For more feedback use the [recursive method](extrapolate-noise.md) with one fewer measurement before the safeguard. Equivalently use fixed equal block counts and take the number of blocks arbitrarily large after the dimension limit. Dropping a single measurement does not affect their limiting fractions. This gives the claimed adaptive guarantee.
