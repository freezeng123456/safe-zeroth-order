# A convex uncertainty set removes the noiseless feedback gain

Including all interpolations between the same two profiles (archived path `README.md`) eliminates the exact minimax advantage at **every dimension and budget**. Winning on both endpoints with a specialized rule cannot by itself establish an improvement on the continuum.

## Characterization

Take $1\le k\le d$ with unit-ball sites and outputs. Let $\mathcal P$ be a compact collection of concave profiles on $[-1,1]$ with 3-Lipschitz derivative, $1\le\psi'\le B$, $\psi'(1)=1$ and a common linear part $\psi(t)=Bt$ for $|t|\le h$, for known $B,h>0$. Use $f(x)=\|x\|^2/2-\psi(e^\top x)$ with unit e and free initial zero. Extend by constant endpoint slopes. The common minimizer is e. Put
$$
 L_\psi(s,r)=(s^2-1)/2+\psi(1)-\psi(rs),\qquad
 V(\psi)=\mathbb E_r\min_{0\le s\le1}L_\psi(s,r),
$$
where $r^2\sim\operatorname{Beta}(k/2,(d-k)/2)$ for $k<d$ and $r=1$ otherwise. For the closed convex hull C of the profiles the noiseless risks satisfy
$$
 \max_{\psi\in\mathcal P}V(\psi)
 \ \le\ R_{\rm adaptive}(\mathcal P)
 \ \le\ R_{\rm batch}(\mathcal P)
 \ \le\ \max_{\psi\in C}V(\psi).
$$
All four quantities agree for a convex family. The possible gain is at most the increase of this value under convexification. A nonconvex family can also have zero gain.

### Lower bound even for sequential queries

Fix a profile and draw e uniformly before learner randomization. Grant the profile and the exact inner product with e at each queried vector. This richer experiment simulates exact values. Given the private seed and history, the remaining component of e is uniform on the sphere in the unexplored complement with the corresponding residual length. This follows inductively since each next direction is fixed given that history. Removing the old projection and normalizing a new direction thus reveals exactly one spherical coordinate. Enhance any redundant query by granting an unused orthogonal coordinate. After k coordinates the projected length has the law above regardless of strategy.

Conditional reflection symmetry, convexity and monotonicity give an optimal output along the projection with length minimizing $L_\psi(s,r)$. Thus the expected gap is at least $V(\psi)$. Take the supremum. Zero errors are also legal in the noisy model.

### A single batch implementing the saddle decision

Let $\psi_*$ maximize V on C. A maximizer exists by compactness, since the functions and derivatives are uniformly bounded and equicontinuous. Probe k orthogonal Haar directions at a common positive radius at most $\min(h,1)$. The shared linear response gives all k projected coordinates exactly. Output in that direction with length $s_*(r)$ minimizing $L_{\psi_*}(s,r)$. Use zero if r vanishes.

Take any $\psi\in C$. The unique minimizer varies continuously along the segment from $\psi_*$ to $\psi$, by compactness and strong convexity. The right derivative of the minimum along this segment at zero is
$$
 L_\psi(s_*(r),r)-L_{\psi_*}(s_*(r),r).
$$
Evaluating the affine change at the old and new decisions sandwiches the finite difference quotient. Boundedness permits averaging. Since $\psi_*$ maximizes V, the expected derivative is nonpositive. The batch therefore has expected gap at most $V(\psi_*)$ on every profile and every fixed e. The common minimizer makes the gap affine in the profile.

## Noise and interpretation

If the common probing radius is $\rho$ and errors are bounded by $\delta$, the recovered vector has norm error at most $\epsilon=2\sqrt k\,\delta/(B\rho)$ after projection onto the ball. The saddle optimizer changes by at most $\max(B,2)\epsilon$, by strong monotonicity and the parallel and perpendicular derivative bound in the finite proof (archived path `README.md`). Each true objective is $(1+B)$-Lipschitz on the ball. The noisy batch therefore has risk at most $\max_C V+(1+B)\max(B,2)\epsilon$. The ideal saddle action need not minimize each true loss. This gives a linear error bound and leaves exact finite-noise equality open.

For the two-profile example the midpoint has $V>.36493$, above the endpoint-specific adaptive guarantee. This new objective is hard even after revealing its profile. In the original full class the minimizer need not align with the gradient at zero, so the recovery of projected coordinates from a batch can fail.

Related work on [ridge function reconstruction from values](https://ins.uni-bonn.de/media/public/publication-media/mayer_oberwolfach2015.pdf) studies recovering a function through a direction and a scalar profile. Here the loss is a decision gap and the result uses a common minimizer and convex uncertainty.
