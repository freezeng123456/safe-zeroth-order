# Sphere identity and a counterexample to gradient transfer

Take \(d\ge2,\ k=\lfloor d/2\rfloor,\ p=k/d\). The output and queries lie in the closed unit ball. The function is fixed independently of the algorithm's seed. The supplied initial reading is exact, after subtracting the value at 0. Thus the obstructions also apply with an uncertain initial offset. Gaps below are in the clean objective.

## 1. A finite-dimensional noise lower bound on shifted quadratics

For \(f_u(x)=\alpha\|x\|^2/2-\alpha\langle u,x\rangle\), \(\|u\|=1\), \(\alpha\in[1,4]\), write \(m=d-k\) and \(D=d(m+2)/(m(d+2))\). For every adaptive randomized procedure the worst expected gap is at least
\[
  \frac{\alpha}{2}\left[1-p+p\frac{c^2}{c^2+\pi^2\alpha^2D}\right].
\]
At zero noise equality holds on this known-curvature, known-offset family. Independent Haar orthogonal probes recover the projection of \(u\) exactly. In contrast a deterministic procedure can be run on the radial transcript, leaving both signs of a unit vector perpendicular to its queries indistinguishable. The deterministic minimax value on the family is exactly \(\alpha/2\).

**Proof.** Set \(q=\sqrt d\,u\) uniformly distributed on its sphere. After rescaling, observations have form \(Y_j=a_j^\top q+\epsilon_j\), \(\|a_j\|\le1\). For \(c>0\) choose independent errors of density
\[
 \rho(e)=\gamma^{-1}\cos^2(\pi e/(2\gamma))\,\mathbf 1_{\{|e|\le\gamma\}},
 \qquad \gamma=c/\alpha.
\]
The score \(-\rho'/\rho\) has mean zero and Fisher information \(J=\pi^2/\gamma^2\). Averaging over \(q\) and these errors is valid even against a model allowing only deterministic error strategies, since a fixed list of errors is permitted.

At each step grow an orthonormal frame \(B\) by the direction of the query residual against preceding columns, choosing any measurable fresh unit direction when the residual vanishes. Then \(a_j=B r_j\) with \(r_j\) supported on \(1,\ldots,j\). Let \(z=B^\top q\). Conditional on the entire error list and the seed, the law of \(z\) is the usual spherical \(k\)-coordinate marginal. Indeed, conditional on preceding revealed frame coordinates the remaining vector is uniform on its remaining sphere, and the next frame column is fixed. Thus \(z\) is independent of the error list and the seed. The residual of \(q\) outside the final frame has conditional mean zero even given all these data, and expected squared norm \(m\).

At a fixed transcript and seed, the conditional density of \(z\) is proportional to
\[
 P(z)\prod_j\rho(Y_j-r_j^\top z),\qquad
 P(z)\propto(d-\|z\|^2)^{m/2-1},\quad \|z\|<\sqrt d .
\]
This follows from generating the transcript sequentially from the independent \(z\) and error list. Each \(r_j\) depends only on earlier observations and the seed. No differentiability of the query rule is required. The weight \(w=(d-\|z\|^2)/m\) satisfies \(\nabla(wP)=-zP\), and \(wP\) vanishes at the boundary even for \(m=1\). The spherical moments give \(\mathbb Ew=1,\ \mathbb Ew^2=D\). Integrating by parts in \(z\) against the weighted density gives
\[
 \mathbb E\langle \widehat z-z,S\rangle=k,\qquad
 S=-z+w\sum_jr_j[-\rho'(\epsilon_j)/\rho(\epsilon_j)]
\]
for \(\widehat z=B^\top\sqrt d\,\widehat x\). Conditional on \(z\) and the seed the score terms are martingale differences multiplied by predictable vectors of norm at most one. Hence \(\mathbb E\|S\|^2\le k(1+JD)\). Cauchy–Schwarz yields in-frame squared error at least \(k/(1+JD)\). Adding the residual and multiplying by \(\alpha/(2d)\) proves the result. At \(c=0\) the residual argument alone suffices.

## 2. Even exact projected gradients do not transfer the sharp value

For each \(d\) let \(u,v\) be unit vectors with \(v^\top u=.8\). Before subtracting its value at zero, take
\[
 F(x)=2\|x-u\|^2-\tfrac32(.2-v^\top x)_+^2 .
\]
The Hessian where defined equals \(4I\) or \(4I-3vv^\top\), and the gradient is continuous across the interface. Integration along lines shows 1-strong convexity and 4-smoothness globally, with minimizer \(u\) and \(F(u)=0\). Write \(z=-\nabla F(0)/4=u-.15v\), \(e=z/\|z\|\), and let \(P\) be an independent rank-\(k\) Haar projector. Both \(Pz\) and \(Pe\) are legal outputs since \(\|z\|^2=.7825<1\).

For any fixed unit or bounded vector \(a\), \(\mathbb E\|Pa-u\|^2=1-p+p\|a-u\|^2\) and \(v^\top Pa-pv^\top a\to0\) in probability by the spherical projection second moment and polarization. For \(a=z,e\), the limits of \(v^\top Pa\) are respectively \(.325\) and \(.325/\sqrt{.7825}\), both above .2. The hinge therefore has vanishing expected contribution. At \(p\to1/2\) this yields
\[
 \lim\mathbb E F(Pz)=1.0225,\qquad
 \lim\mathbb E F(Pe)=1+2-2(.88)/\sqrt{.7825}>1.
\]
The second rule is given even the true norm of the gradient. This argument concerns those two projection rules only. See [hidden.md](hidden.md) for an obstruction to every adaptive rule.

## Checks on the finite-dimensional identity

The scalar score has squared mean integral
\(\int \rho'^2/\rho=(\pi^2/\gamma^3)\int_{-\gamma}^{\gamma}\sin^2(\pi e/(2\gamma))\,de=\pi^2/\gamma^2\).
Independently of the marginal-density derivation, \(m w/d\) is the residual squared radius fraction on a uniform sphere. It is a ratio of an independent \(\chi_m^2\) to the sum with a \(\chi_k^2\), hence beta with parameters \(m/2,k/2\). This gives \(D=d(m+2)/(m(d+2))\). For \(d=2,k=m=1\), the angular expression \(w=2\sin^2\theta\) gives the same \(D=3/2\) despite the singular unweighted density. As \(c\to\infty\) the lower bound tends to \(\alpha/2\), matching the zero-output upper bound.
