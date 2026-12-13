# A single nonlinear obstruction for adaptive orthogonal signed pairs

At $d=128,\ c=.02,\ D=.02592$, consider **any private policy** that uses at most 31 orthogonal axes in sequence. It may choose each new unit axis and radius $R\in(0,1]$ using its private tape and all previous signed differences. Each pair is at the two antipodes of the chosen radius. The policy observes only the signed difference from each pair. It may return any unit proposal, including outside the observed span, using any nonlinear decoder.

There is a fixed 1-strongly convex, 4-smooth objective of gap exactly $D$, minimizer in the unit ball, and one fixed admissible report field such that
$$
 \Pr\!\left(\cos\left(v,(1-\theta)(-\nabla f(0))+\theta x_*\right)\ge .60\right)
 <.000396<.00043 .
$$
This holds for the exact [ray](../ray.md) weight and in fact every $\theta$, since the two target vectors coincide here. The bound rules out the proposed uniform **sufficient condition** over this entire pilot family. It gives no lower bound on the final objective gap of the resulting solver. It does not cover a policy using both raw readings separately, a second radius on an earlier axis, or general nonorthogonal measurements.

[Exact certificate](family_check.py) · [Log](family_check.log) · [Independent narrower counterexample](critic.md).

## One fixed smooth objective

Write $\gamma=\sqrt{2D}$ and $\kappa=3/4$. For orthonormal $u,w$ take the circular cone in $u^\perp$
$$
 K=\{tw+s:t\ge\|s\|,\ s\perp u,w\}.
$$
Let $\varphi(0)=0$ and $\varphi'(r)=\min(3r,\sqrt 2\,\gamma\kappa)$ for nonnegative $r$. Set
$$
 f(x)=\tfrac12\|x\|^2-\gamma u^\top x+
 \varphi\!\left(\operatorname{dist}(P_{u^\perp}x,K)\right).
$$
The last term is nonnegative and zero all along the $u$-axis. It is convex and 3-smooth. Indeed at $z=P_{u^\perp}x$ it equals
$$
 \sup_{p\in K^\circ,\ \|p\|\le\sqrt 2\gamma\kappa}
      \{\langle p,z\rangle-\|p\|^2/6\},
$$
where $K^\circ$ is the polar cone in $u^\perp$. To see this, the linear support on the polar unit ball is the distance to $K$, by orthogonal projection. Maximizing over the norm yields $\varphi$. The maximizing vector is the projection of $3z$ onto the clipped polar cone, a 3-Lipschitz function. The full $f$ therefore satisfies the curvature bounds, $-\nabla f(0)=x_*=\gamma u$, and $f(0)-\min f=D$.

## One fixed field, at all radii

Write $f_o(x)=(f(x)-f(-x))/2$. With $\delta=.02/\sqrt{128}$ report
$$
 y(x)=f(x)+\operatorname{clip}_{[-\delta,\delta]}
       \big(-\gamma(u+\kappa w)^\top x-f_o(x)\big).
$$
This field satisfies $y(0)=0$ and is determined solely by the objective parameters and the present site. It can be defined before any private draw. Its odd part will produce **exact linear measurements of another vector** on a large set of axes.

For an axis $v$ put $a=u^\top v$, $b=w^\top v$, $M=\sqrt{1-a^2-b^2}$, and
$$
 C=6\delta/(\gamma^2\kappa^2)<1 .
$$
Call the axis good when $|b|\le CM$. When $M=0$ and $b=0$ the claim is immediate. Otherwise the distances to $K$ at the two projected sites are $R(M\mp b)/\sqrt2$, by projecting onto the boundary line of the 45-degree cone. Put $\sigma=|b|/M$ and $r=3RM/(2\gamma\kappa)$. The magnitude of the required odd correction is
$$
 \frac{\gamma^2\kappa^2}{6}
 \left[(1-r(1-\sigma))_+^2-(1-r(1+\sigma))_+^2\right].
$$
This follows by writing $\varphi$ as its linear continuation plus the squared positive-part correction. For $r\le1/(1+\sigma)$ the bracket is $4\sigma r(1-r)\le\sigma$. Thereafter only the first square can remain and it decreases to zero. Thus for every radius the required correction is at most $\delta$ on a good axis. There
$$
 (y(-Rv)-y(Rv))/(2R)=\gamma (u+\kappa w)^\top v .
$$
Huber truncation makes the deception simultaneous across radii.

## Why adaptive axes and arbitrary output are covered

Draw $(u,w)$ as a uniform orthonormal pair independently of the policy tape for the averaging proof. In the **actual** experiment, expose to the analysis both hidden coordinates on each newly chosen axis. The reports on that axis are functions of those coordinates and radius. Conditioned on the tape and all such exposures, rotating the remaining hidden components in the unused space preserves their law. So each new pair of coordinates has exactly the conditional law obtained by taking the next axis of a deterministic orthonormal list. After the pilot append the normalized residual of the proposed output outside the span if it is nonzero, then pad to 32 axes. All extensions can be made from exposed data and the tape. This proves the joint law of coordinates on this list is that of the first 32 rows of a Haar two-frame. In particular it holds without independence of the chosen physical axes and the objective.

On success the sum of the first 32 squared $u$-coordinates must be at least $.36$ since the output belongs to that span. Conditional on the $u$-coordinate vector in this Haar representation, each $w$-coordinate divided by the square root of one minus the corresponding squared $u$-coordinate has the marginal law of a sphere coordinate $X$ in $\mathbb R^{127}$. This follows by completing the representation to a full Haar pair. The coordinate need not be independent across sites. With $P\sim\operatorname{Beta}(16,48)$, a union bound gives
$$
 \Pr(\text{success with any bad query axis})
 \le 31\Pr(P\ge .36)\Pr\!\left(|X|>C/\sqrt{1+C^2}\right)<.000066.
$$
A residual output axis is never charged as a query.

In the **ideal** experiment give only exact measurements of
$z=(u+\kappa w)/\sqrt{1+\kappa^2}$, with the appropriate common scaling. Couple using the same tape. Whenever every actual axis was good the two transcripts and outputs agree. Hence it suffices to bound unconditional ideal success. Conditioning the ideal calculation on good axes would leak information.

Expose 32 axes as above, this time using only $z$. The squared projection of $z$ has the same beta law $P$. Given $z$ and the tape, the output $v$ is fixed while
$u=(z+\kappa z')/\sqrt{1+\kappa^2}$ with $z'$ uniform on the sphere in $z^\perp$. Write $d_0=z^\top v\le\sqrt P$. Conditional success requires
$$
 X\ge\frac{.75-d_0}{.75\sqrt{1-d_0^2}} .
$$
The threshold decreases with $d_0$. Thus replacing $d_0$ by $\sqrt P$ bounds the probability above. The [checker](family_check.py) evaluates the resulting one-dimensional expectation by an upper sum on 4,096 equal intervals. It uses exact integer beta tails for $P$ and $(1+X)/2\sim\operatorname{Beta}(63,63)$, rounding thresholds down and bounding conditional probabilities above by one for $P\ge9/16$. Ideal success is less than .000330.

The combined rational upper bound is below .000392739. Averaging over the hidden frame yields one fixed frame with success below .000396 over private randomness alone. All inequalities use a fixed error field, a special case of the permitted adaptive errors.
