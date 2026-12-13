# A local price for mixing a fresh direction into a curvature measurement

Use the noiseless [boundary spikes and rank oracle](spike_new.md). Two unknown curvatures change the picture near isotropy. For the two-batch design below, **estimating a scalar curvature on the whole pilot and sacrificing one direction is locally optimal** to first order. Mixing an extra direction into the curvature reading increases the leading loss even under arbitrary postprocessing. Moving some probes to the measured center also has a cost.

This is a local, growing-dimension result for a specified design. It does not give a finite-128 lower bound, a guarantee far from equal curvatures, or a lower bound against all feedback designs. For a finite-dimensional obstruction against unrestricted adaptive policies see the [isotropic calculation](spike_new.md).

## Design and comparison

Take even $d$, $k=d/2$. Use $m$ orthogonal directions in the first block, one fresh unit vector $v$, then $n=k-m-1$ remaining orthogonal directions, all in a private Haar frame independent of the fixed objective. Write $m/d\to a\in(0,1/2)$, $w=1/2-a$. Also allow $m=k-1,n=0$ with $a=1/2,w=0$. The first block estimates the negative gradient at zero in its own span. Let $e$ be that estimate normalized. The next batch reads the value at
$$
 x=t e+h v,\qquad C=(t^2+h^2)/2>0,\qquad h\ge0,
$$
and estimates the negative gradient in the remaining $n$ directions at $x$. Use fixed $t,h$ with $2C\le1$. Take $2C<1$ when $n>0$ for positive forward radii. The estimates can be ideal directional derivatives or raw one-sided differences with common positive radius $\eta_d=o(d^{-3/2})$. In the latter case these are exactly $m+1+n=k$ paid sites using the given zero at zero. Any output rule in the unit ball is allowed. Coefficients $t,h$ and block sizes are prescribed, independent of the reports.

Choose any interior $\lambda_0\in(1,4)$ and write
$$
 \lambda=\lambda_0(1+\theta/\sqrt d),\qquad
 \beta=\lambda_0(1+(\theta+\phi)/\sqrt d).
$$
For each fixed compact parameter set these are admissible for sufficiently large $d$. Let $X_*$ be the optimal answer in the whole rank-$k$ frame given the objective, including $v$ even if $h=0$. The local bound, with the infimum over final decoders, is
$$
 \lim_{M\to\infty}\liminf_{d\to\infty}
 \inf_X\sup_{\substack{|\theta|,|\phi|\le M\\\|u\|=1}}
 \frac{2d}{\lambda_0}\mathbb E[f(X)-f(X_*)]
 \ \ge\
 1+\frac{(D-C/2)^2/2+V C^2+(1/4-V)h^2}
 {2D^2+2V C^2+4Vh^2},                                     \tag{1}
$$
where $b=-t\sqrt a$, $V=2awb^2$, $D=C-b^2/2-2wbC$. The weighting $2d/\lambda_0$ makes one lost isotropic direction cost exactly one. The same leading comparison arises with $2d/\lambda$.

Here $0\le V\le1/8$ by $aw\le1/16$ and $b^2\le1$. For $V=0$, either $t=0$ or $w=0$, and $D\ge C/2>0$. Thus (1) is strictly greater than one except for the pure final curvature reading $w=h=0$. For $a=.25$, the coefficients are

| Center coefficient $t$ | Fresh coefficient $h$ | Local lower coefficient |
|---:|---:|---:|
| .8 | 0 | 1.065718 |
| −.8 | 0 | 1.032946 |
| .8 | .2 | 1.107600 |
| −.8 | .2 | 1.144129 |

With all $k-1$ pilots first, $t=.8,h=.2$ gives 1.155093. These figures concern the worst local risks. They do not imply those losses at the single point $\theta=\phi=0$.

## The one-direction upper comparison

At $m=k-1,h=0,t\ne0$, write $L$ for the unscaled length of the negative gradient estimate. On exact directional data, $L=\lambda\|P_m u\|$ and
$$
 K=2[f(te)+tL]/t^2=\beta+(\lambda-\beta)\|P_m u\|^2.
$$
Return $\min(1,L/K)e$. This attains the rank-$(k-1)$ oracle for every spike. Before clipping, the improvement of a rank-$j$ span at squared projection $p$ is $\lambda^2 p/[2(\beta+(\lambda-\beta)p)]$. Its derivative is $\lambda^2\beta/[2(\beta+(\lambda-\beta)p)^2]=\lambda_0/2+O_M(d^{-1/2})$ uniformly on $[0,1]$. The mean increment in $p$ from adding $v$ is $1/d$. Clipping is inactive for $p\le .75$ for large $d$, and the upper tail costs exponentially little by the beta law. Hence the normalized excess tends to one uniformly on each local box. Positive forward radii perturb the gradient vector by $O(\sqrt d\,\eta_d)=o(1/d)$. In the displayed formula for $K$, replacing the true gradient length by $L$ instead of its component along the observed $e$ causes error of the same order. The directional curvature along $e$ also differs from the ideal one by $O(\sqrt d\,\eta_d)$ when $\|P_m u\|\ge1/4$. The complementary event is exponentially small. The output perturbation on the good event is $o(1/d)$, sufficient by Lipschitz continuity.

## Reduction to a Gaussian experiment

For the lower bound average over a uniform $u$ independent of the private tape, and use a smooth compactly supported prior on $(\theta,\phi)$. Write $q_A,q_B,q_v$ for the components of $u$ in the two blocks and along $v$, $g=\sqrt d\,q_v$, $s=u^\top x$. For the analyst $\lambda_0$ is known. Divide the two negative gradient estimates by $\lambda_0$ and call the results $A,B$. First consider ideal directional derivatives, so
$$
 A=(1+\theta/\sqrt d)q_A,\quad B=[1+(\theta-\phi s)/\sqrt d]q_B,
 \qquad s=t\|q_A\|+hg/\sqrt d.
$$
The block directions $e=A/\|A\|$ and $B/\|B\|$ are independent uniform directions ancillary to the lengths, $g$ and parameters. Empty blocks are omitted throughout. The remaining observations can be written as
$$
 Z_A=\sqrt d(\|A\|-\sqrt{m/d}),\quad
 Z_B=\sqrt d(\|B\|-\sqrt{n/d}),\quad
 T=\sqrt d[C-t\|A\|-f(x)/\lambda_0]
 =h(1+\theta/\sqrt d)g-C\theta-(C-s^2/2)\phi.
$$
Put $l=(\sqrt a,\sqrt w)^\top$. Their joint limit is
$$
 \binom{Z_A}{Z_B}
 =\binom{\sqrt a\,\theta}{\sqrt w(\theta+b\phi)}
 +\xi,\quad \xi\sim N(0,\tfrac12(I-ll^\top)),\qquad
 T=hg-C\theta-(C-b^2/2)\phi,\quad g\sim N(0,1),           \tag{2}
$$
with independent $\xi,g$.

For an arbitrary decoder it is important that convergence suffice for Bayes lower bounds. Here the joint law of $(Z_A,Z_B,T,\phi,g)$ converges in total variation under any such prior. To verify this, set $r=\|q_A\|$, $z=\|q_B\|$. The density of $(r,z,g)$ is proportional to
$$
 r^{m-1} z^{n-1}(1-r^2-z^2-g^2/d)_+^{(d-k-2)/2}.
$$
When the second block is empty drop its coordinate and factor. After centering $r,z$ at $\sqrt{m/d},\sqrt{n/d}$ and scaling by $\sqrt d$, a log expansion on compact sets gives the Gaussian density above. In detail the linear terms vanish in the limit, the radial quadratic term is $-\|\xi\|^2-2(l^\top\xi)^2$, and the $g$ term is $-g^2/2$. Tightness follows from the bounded second moments by the beta laws, so the compact expansions normalize and give $L^1$ convergence. In these centered variables and the prior variables, the map to $(Z_A,Z_B,T,\phi,g)$ converges in $C^1$ on compacts to an invertible affine map with absolute determinant $C$. One can restrict to any fixed compact box, apply change of variables there and then increase the box. This proves the total variation statement even when $h=0$.

For $p=\|q_A\|^2+\|q_B\|^2+q_v^2$, with probability tending to one $p\to1/2$ and the rank oracle is interior. Its vector in the frame is $(q_A,q_B,q_v)[1-\phi/(2\sqrt d)+o_P(d^{-1/2})]$. Express the first two components along the observed directions, subtract the observed lengths $(\|A\|,\|B\|)$, and multiply all three components by $\sqrt d$. The limiting target becomes
$$
 Y=\left(-\sqrt a(\theta+\phi/2),\,
          -\sqrt w[\theta+(b+1/2)\phi],\,g\right).        \tag{3}
$$
The unobserved residual outside the frame has conditional mean zero given parameters, observed coordinates and tape. Removing an output component there can only decrease its averaged loss by convexity and symmetry. In the frame the curvature is $\lambda_0[1+O_M(d^{-1/2})]$ in all directions. The normalized excess therefore bounds the squared error of estimating (3) from below up to a factor tending to one and the target approximation.

For precision, $\theta$ in (3) may be reconstructed in the limit from $(T,\phi,g)$ by (2), with error $o_P(1)$ in the original experiment. Bayes risk convergence from below follows first for squared loss truncated at any fixed level, which is bounded and uniformly Lipschitz in the target. The total variation statement then applies uniformly to all decoders. As the truncation increases the conditional infima converge to the ordinary conditional variance trace. Indeed any sequence of near-minimizing actions must stay bounded at a fixed posterior with finite second moment, since escaping actions with increasing truncation have divergent loss by Fatou. Take a subsequence and apply Fatou again. This justifies the untruncated Bayes lower bound.

## Computing the coefficient

Let $\psi=\theta+2wb\phi$. In the first two rows of (2) the columns for $(\psi,\phi)$ are $l$ and $j=(-2wb\sqrt a,2ab\sqrt w)^\top$. They are orthogonal and $\|j\|^2=V$. The first two rows have information matrix $\mathrm{diag}(2,2V)$ by the covariance in (2). For $h>0$ the last observation has mean $-C\psi-D\phi$ and variance $h^2$. As $g=(T+C\psi+D\phi)/h$, the two matrices governing parameter precision and target squared error are
$$
 F=\begin{pmatrix}2&0\\0&2V\end{pmatrix}
   +\frac{zz^\top}{h^2},\qquad
 L=\begin{pmatrix}1/2&1/4\\1/4&V+1/8\end{pmatrix}
   +\frac{zz^\top}{h^2},\qquad z=(C,D)^\top .
$$
For a centered Gaussian prior of covariance $\tau^2 I$ in $(\psi,\phi)$, the Bayes risk of (3) is $\operatorname{tr}[(F+\tau^{-2}I)^{-1}L]$. Smooth compact truncations of this prior give the same limit as their support grows. For example the truncated Bayes risk times the prior's retained mass is at most the original risk. Conversely the optimal truncated-prior predictor has bounded first two coordinates of order the support radius. Its third coordinate is $(T+C\widehat\psi+D\widehat\phi)/h$, so extending it onto the omitted Gaussian tail costs $o(1)$ in integrated squared loss. At $h=0$ the estimate of $g$ is zero. This argument allows $\tau\to\infty$ after increasing $M$.

For $h>0$ write $S=zz^\top/h^2$. Expansion gives
$$
 \det F\,[\operatorname{tr}(F^{-1}L)-1]
 =\tfrac12 S_{22}+(V+\tfrac18)S_{11}-\tfrac12 S_{12}+\tfrac14-V.
$$
Dividing by $\det F$ proves (1). For $h=0$, (2) gives an exact scalar constraint $C\psi+D\phi=-T$. The unobserved $g$ independently costs one. Along the free line direction $(D,-C)$ the remaining risk in the diffuse prior limit is the ratio of the two quadratic forms without $S$ on this direction. This is exactly the fraction in (1) at $h=0$.

## Positive radii

The same lower bound holds for actual values with $\eta=\eta_d=o(d^{-3/2})$. Here is a density comparison that prevents unmodeled information in small angular perturbations from invalidating the derivative calculation.

At finite radius the ideal expressions for $A_i,B_i$ each acquire the summand
$$
 -\frac{\eta}{2}\left[1+\frac{\theta+\phi(1-q_i^2)}{\sqrt d}\right].
$$
Use $e=A/\|A\|$ as observed and $s=t e^\top q_A+hg/\sqrt d$. The formula for $T$ acquires the extra term $\sqrt d\,t[(1+\theta/\sqrt d)e^\top q_A-\|A\|]$. Compare the joint densities of $(A,B,T,\phi,g)$ for positive and zero radius. Restrict $g,\theta,\phi$ to a fixed bounded region, $\|q_A\|$ bounded away from zero, and $p$ bounded away from one. Such restrictions lose arbitrarily little mass as the bounds expand. At fixed $(A,B,\phi,g,\theta)$ the scalar equations for $q_A$, then $q_B$, are strictly monotone coordinate by coordinate. Their slopes are respectively $1+\theta/\sqrt d+O(\eta/\sqrt d)$ and $1+(\theta-\phi s)/\sqrt d+O(\eta/\sqrt d)$. Their inverse vectors differ from the zero-radius versions by $O(\sqrt d\,\eta)$ at fixed $\theta$.

Holding $(A,B,\phi,g)$ fixed, $T$ differs by $O(d\eta)$ at fixed $\theta$, and its derivative in $\theta$ is $-C+O(d^{-1/2}+d\eta)$ in both experiments. This follows by differentiating the inverse coordinate equations, for which $\|\partial_\theta q_A\|=O(d^{-1/2})$, and using the displayed summand for the extra term. Consequently for the same joint record the reconstructed $\theta$ differs by $O(d\eta)$ and the reconstructed $q$ by $O(\sqrt d\,\eta)$. The change of variables uses the product of the coordinate slopes and the final absolute derivative of $T$. The log product differs by $O(d^{3/2}\eta)=o(1)$, since a $O(d\eta)$ shift in $\theta$ alters each coordinate slope by $O(\sqrt d\,\eta)$. The spherical log density $[(d-k-2)/2]\log(1-p)$ differs by the same order. On compact subsets where the smooth prior density is bounded below its ratio tends uniformly to one. Removing the restrictions costs arbitrarily little under the zero-radius law, so density overlap tends to one. The target perturbation in the scaled coordinates also vanishes since $d\eta=o(1)$. The preceding truncated-loss proof now applies. No uniformity in vanishing $C$ or larger probe radii is claimed.
