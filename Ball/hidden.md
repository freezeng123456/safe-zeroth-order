# A strict obstruction to transfer from quadratics

Let \(d\ge2,\ k=\lfloor d/2\rfloor\). Queries and output lie in the unit ball, and the initial report is zero. For the lower-bound prior in this section the report is exact. In the two restricted-family comparisons the clean intercept may differ from the initial reading by the allowed error. The random objective is chosen independently of the algorithm’s private randomness. For the entire class of 1-strongly convex, 4-smooth functions, even with exact values,
\[
 \liminf_{d\to\infty} V_{\rm adaptive}(d,0)\ \ge\ 1.00110592,
 \qquad
 \liminf_{d\to\infty} V_{\rm nonadaptive}(d,0)\ \ge\ 1+\frac{9}{265}.
\]
The second bound alone does not establish an adaptive advantage. Both bounds continue to hold at any noise level by setting all errors to zero.

**Construction.** Let \(e,w\) be independent \(N(0,I_d/d)\). Choose fixed \(\lambda,\mu>0\) with \(\lambda^2+\mu^2=1\), \(b>0\), \(B=b\mu<1\), \(A_d=\sqrt{1-d^{-1/4}-B^2}\) for sufficiently large \(d\), and \(A=\sqrt{1-B^2}\). Write
\[
 u=A_d e+B w,\quad v=\lambda e+\mu w,\quad
 h(s)=\tfrac{L}{2}[(t-s)_+^2-(\delta-s)_+^2],
 \qquad t=\delta+4b/L,\quad 0<L<3,\quad\delta>0.
\]
The clean function before subtracting its value at 0 is
\[
 F(x)=2\|x-u\|^2-h(v^\top x).
\]
The derivative of \(h\) equals \(-4b\) below \(\delta\), rises linearly to zero and is zero above \(t\). When \(\|u\|\le1,\ L\|v\|^2\le3,\ v^\top u\ge t\), this gives an admissible continuously differentiable objective with minimizer \(u\) and \(F(u)=0\). These conditions hold with probability tending to one provided \(t<\lambda A+\mu B\). Whenever \(v^\top x\le\delta\),
\[
 F(x)-F(0)=2\|x\|^2-4(A_d-b\lambda)e^\top x .
\]
In particular **no** component of \(w\) is revealed in this region, even by noiseless differences of nearly coincident queries.

**Simulated experiment.** Set \(n=\lfloor qd\rfloor\), \(0<q\le1/2\). Simulate the first \(n\) readings by the preceding linear formula everywhere, then give exact readings of \(F-F(0)\). Use the same seed as the actual algorithm. The simulated and actual transcripts agree with probability \(1-o(1)\) whenever
\[
 \lambda\sqrt q<\delta .
\]
To see this, reveal one fresh coordinate of \(e\) in the growing query frame at each simulated step, padding by any measurable orthogonal unit vector when a query is dependent. Their squared sum through step \(n\) is \(\chi_n^2/d\), bounding the square of every \(e^\top x_j\) for \(j\le n\). The first \(n\) simulated points are independent of \(w\), so the largest absolute \(w^\top x_j\) is \(o_P(1)\) by a Gaussian tail union bound. For nonadaptive designs all points are independent of \(e,w\), so we can take \(n=k\) for **any** fixed \(\delta>0\).

**Information upper bound in the simulation.** Enlarge the data to include one new coordinate of \(e\) per step and one new coordinate of \(w\) per step after \(n\), using separate padded frames containing their respective queries. Each direction is fixed by previously enlarged data and the seed. This genie supplies enough to reconstruct all simulated observations. Inductively the residuals given these data are independent centered Gaussians with covariance \(1/d\) on their respective remaining orthogonal spaces. Denote the conditional means by \(\bar e,\bar w\). Then
\[
 \|\bar e\|^2\to 1/2,\qquad \|\bar w\|^2\to1/2-q,\qquad
 \bar e^\top\bar w\to0
\]
in probability. The first two norms are scaled chi-squares. For the last, conditional independence gives \(\bar e^\top\bar w=\mathbb E[e^\top w\mid{\rm data}]\), with second moment at most \(1/d\).

Let \(x_*=A_d\bar e+B\bar w\). This conditional mean is used only in a tangent inequality and need not be a legal output. Conditional Gaussian residual variances and the above limits give
\[
 v^\top x_*\to \lambda A/2+\mu B(1/2-q).
\]
Require this limit to exceed \(t\). Then \(h(v^\top x_*)\) and \(h'(v^\top x_*)\) vanish with probability tending to one. For every simulated output \(X\) in the ball, the supporting tangent at \(x_*\) gives
\[
 \mathbb E F(X)\ \ge\ 2\mathbb E\|x_*-u\|^2+
 4\mathbb E\langle x_*-u,X-x_*\rangle-o(1)
 =2[A_d^2(1-k/d)+B^2(1-(k-n)/d)]-o(1).
\]
The inner product has expectation zero by conditioning on the enlarged data. More explicitly, use the tangent on the event where the function is admissible and \(v^\top x_*\ge t\), then remove the event indicators at cost \(o(1)\). All quantities involved are bounded by polynomials in \(1+\|e\|+\|w\|\), since conditional means are orthogonal projections. Gaussian norm moments are uniformly bounded, so this also justifies coupling to the actual transcript and restricting the prior to admissible functions. All probability and moment bounds are uniform in the algorithm. Consequently the limiting lower bound is \(1+2qB^2\).

**Constants.** For adaptive designs use \(\lambda=.6,\mu=.8,b=.12,L=2.9,\delta=.155,q=.06\). Here \(\lambda\sqrt q<.147<\delta\) and \(t<.321<.332<\lambda A/2+\mu B(.5-q)\). The gain is \(2(.06)(.096)^2=.00110592\). For nonadaptive designs use \(\lambda=\mu=1/\sqrt2,\ q=1/2\). First fix any \(B/A<3/16\). Choosing \(L\) sufficiently close to 3 and \(\delta>0\) sufficiently small makes \(t<\lambda A/2\). Then let \(B/A\) approach \(3/16\) from below, yielding \(B^2\to9/265\).

This obstruction exploits a hidden linear component of the minimizer and a region where the correction h is affine while the full objective remains quadratic. It does not assert that a particular optimizer attains either bound.

## A robust adaptive separation on a restricted family

Here the family changes. Take **orthonormal** \(e,w\) in arbitrary unknown orientation. Keep \(F,h,u,v\) above with \(\lambda=.6,\mu=.8,b=.12,B=.096,A_d=A=\sqrt{1-B^2},L=2.9,\delta=.01\). Thus \(t=.175517\ldots\) and \(\kappa=A-b\lambda>0\). The observed function is \(F-F(0)+s\), \(|s|\le c/\sqrt d\), with the supplied reading 0. For \(0\le c\le.02\), even against reactive errors, the restricted family satisfies
\[
 \limsup V_{\rm adaptive}\ <1.00387<1.009216\ \le\ \liminf V_{\rm nonadaptive}.
\]

For the lower bound choose \(s=0\), exact readings and a Haar pair. With probability \(1-o(1)\) all nonadaptive probes lie below the threshold \(\delta\) by spherical concentration. Couple to the linear simulation and reveal \(Pe\), where \(P\) projects onto the padded rank-\(k\) query span. The posterior mean of \(u\) is \(x_*=APe\), since \(w\) has mean zero conditional on \(e\). We have \(v^\top x_*\to\lambda A/2>t\) because \(w^\top Pe\to0\) by its conditional second moment. The tangent argument gives \(2(1-A^2k/d)-o(1)\to1+B^2\).

For the upper bound draw a Haar frame. Use the first \(n=\lfloor .15d\rfloor\) unit columns as probes with span projector \(P\). Estimate their \(e\)-coordinates by \((2-y_j)/(4\kappa)\), giving vector \(E\) in that span. Outside an event of probability \(o(1)\) all these probes are below \(\delta\), so \(\|E-Pe\|\le\eta=\sqrt{.15}\,c/(2\kappa)\) even with an unknown offset. Use one call at \(a=.9 E/\|E\|\) and the remaining \(k-n-1\) calls at \(a+.4r_j\) for fresh frame columns with span projector \(Q\). Return zero if \(E=0\). The displaced queries have squared norm .97. Uniformly over errors,
\[
 v^\top a\ge .9\lambda\sqrt{.15}-1.8\eta/\sqrt{.15}-o_P(1)>.189-o_P(1),
 \qquad \max_j |v^\top r_j|=o_P(1).
\]
Indeed \(\|Pe\|\to\sqrt{.15}\), \(w^\top Pe\to0\), and normalizing a perturbed vector changes its direction in Euclidean norm by at most twice the perturbation divided by the unperturbed norm. Thus all later points exceed \(t\) with probability tending to one. Estimate \(u^\top r_j\) by \([.32-y(a+.4r_j)+y(a)]/1.6\) and collect these in \(U\). The error is \(\|U-Qu\|\le\zeta+o(1)\), where \(\zeta=\sqrt{.35}\,c/.8\).

Project \(AE+U\) onto the unit ball. The clean gap is at most twice squared distance to \(u\), and projection can only decrease that distance. The three orthogonal spaces \(P,Q,I-P-Q\), with \(\|Pw\|\to\sqrt{.15}\) and \(\mathbb E\|(I-P-Q)u\|^2\to1/2\), give
\[
 \limsup V_{\rm adaptive}\le 1+2[(B\sqrt{.15}+A\eta)^2+\zeta^2]<1.00387.
\]
All exceptional events cost \(o(1)\) because the output is in the ball and the clean gap is bounded by 8. Haar symmetry makes the estimates uniform over orientations. This proves a strict advantage for this family only, without comparing the two minimax values on the full smooth class.

## The advantage extends to rank-one anisotropic quadratics at positive noise

This is a second restricted family. Let \(e,w\) be unknown orthonormal vectors, \(\lambda=\mu=1/\sqrt2\), \(v=\lambda e+\mu w\), \(\ell=3/4\), \(\kappa=\sqrt{2/17}\). Take Hessian \(4I-3vv^\top\), unit minimizer \(u=\kappa(e+3\lambda v)\), and initial clean offset \(|s|\le c/\sqrt d\). Then
\[
 f(x)=s+2\|x\|^2-4\kappa e^\top x-2\ell(v^\top x)^2,\qquad
 f(x)-f(u)=f(x)-s+C,\qquad C=10/17.
\]
For every **fixed** \(0<c\le.02\),
\[
 \limsup V_{\rm adaptive}\le .440257<.443438\le\liminf V_{\rm nonadaptive}.
\]

**Nonadaptive lower bound.** Under a Haar pair at \(s=0\), the adversary adds \(\min\{2\ell(v^\top x)^2,c/\sqrt d\}\). With probability \(1-o(1)\) the rank-one term is canceled at every nonadaptive point because the maximum squared projection is \(O_P(\log d/d)\). Coupling to complete cancellation costs \(o(1)\). Give the algorithm \(Pe\) for the padded query projector of rank \(k\). Conditional on this information,
\[
 \mathbb E[vv^\top\mid Pe,P]=\lambda^2(Pe)(Pe)^\top+O(1/d)
\]
in operator norm, by uniformity of the residual of \(e\) and conditional uniformity of \(w\) perpendicular to \(e\). Minimizing the conditional expected quadratic over all \(x\) after dropping the uniformly negligible term, and using \(\|Pe\|^2\to p=1/2\), gives
\[
 R_0=C-\frac{2\kappa^2p}{1-\ell\lambda^2p}=.443438914\ldots
\]
as a lower bound. This cancellation argument does not cover \(c=0\).

**Adaptive upper bound.** Split a Haar frame as in the preceding example, with pilot projector \(P\) of rank \(\lfloor qd\rfloor\), \(q=.15\), and fresh projector \(Q\) of rank \(k-\lfloor qd\rfloor-1\), \(r=p-q=.35\). Define
\[
 D=1-\ell(\lambda^2q+r),\quad
 \xi=\kappa\lambda p/D,\quad \sigma=\xi/(\lambda\sqrt q),\quad\rho=.7.
\]
Estimate \(Pe\) as before by pilot coordinates \((2-y_j)/(4\kappa)\) in vector \(E\). Use the anchor \(a=\sigma E/\|E\|\) and points \(a+\rho r_j\) along fresh columns, all feasible since \(\sigma<.651\). If \(E=0\), return 0. Return the ball projection of
\[
 X=(\kappa+\ell\xi\lambda)E+
 \sum_j r_j\frac{2\rho^2-y(a+\rho r_j)+y(a)}{4\rho}.
\]
Compare to the ideal vector
\(X_*=(\kappa+\ell\xi\lambda)Pe+Q(\kappa e+\ell\xi v)\).
For a fixed Haar subspace fraction \(s'\), projected inner products of bounded fixed vectors converge to \(s'\) times their original inner products. Thus \(v^\top X_*\to\xi\), and direct substitution gives limiting gap
\[
 R_1=C-2\kappa^2[p+\ell\lambda^2p^2/D]\approx .438208311 .
\]
The projected gradient at \(X_*\) is \(-4\ell\xi\mu Pw+o_P(1)\) in \(P\) and \(o_P(1)\) in \(Q\).

Uniformly over reactive errors, the pilot estimation error is at most \(\eta+o_P(1)\), \(\eta=\sqrt q\,c/(2\kappa)\). The diagonal quadratic terms have vector norm \(O_P(\log d/\sqrt d)\) over all original frame columns. Hence \(|v^\top a-\xi|\le2\sigma\eta/\sqrt q+o_P(1)\). Expanding the fresh differences, the \(P,Q\) components of \(X-X_*\) have norms bounded up to \(o_P(1)\) by
\[
 \Delta_P=(\kappa+\ell\xi\lambda)\eta,\qquad
 \Delta_Q=2\ell\sigma\eta\sqrt{r/q}+\sqrt r\,c/(2\rho).
\]
At \(c=.02\) these are .004939 and .025269 rounded upwards. The limiting norm of \(X_*\) is below .315, so the ball projection is inactive with probability \(1-o(1)\). The exact quadratic expansion, \(\|Pw\|\to\sqrt q\), and the bounded exceptional loss give
\[
 \limsup V_{\rm adaptive}\le R_1+4\ell\xi\mu\sqrt q\,\Delta_P+
 2(\Delta_P^2+\Delta_Q^2)\le .440256387 .
\]
The first-stage estimate makes the quadratic cross term visible in fresh probes.
