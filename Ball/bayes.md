# Lower bounds for adaptive private probes

Write \(a=c/4,\ k=\lfloor d/2\rfloor,\ \rho=k/d\). The subclass \(f_u(x)=2\|x\|^2-4\langle x,u\rangle\) has exact initial reading zero. After rescaling, a reply is \(Y_i=\langle x_i,\sqrt d\,u\rangle+\eta_i\), with \(|\eta_i|\le a\). In this note **R is squared error in u**. Multiply by 2 for objective gap. All logarithms are natural.

Freeze the private seed only for analysis. Bayes lower bounds use a prior independent of the seed. Random noise tapes independent of both can be fixed by averaging. The quantizer below uses only observed queries and replies, as well as the fixed clean parameter for evaluating the current true projection. All its bin centers can be computed by replay of observed queries with the specified prior. No private seed is needed.

## Sphere and adaptive coordinates

For u uniform on the unit sphere, run Gram–Schmidt online on the queries, padding with a measurable arbitrary fresh unit vector if the new residual vanishes. Denote these axes by \(w_i\). Conditional on previous exact coordinates and previous independent error seeds, the complement is uniform on its residual sphere. Thus \(Z_i=\sqrt d\langle w_i,u\rangle\) has the joint law of the first k coordinates of a uniform radius-\(\sqrt d\) sphere. For a fixed query transcript the projection vector is \(B(Y)Z\) for a lower triangular B with predictable rows of norm at most 1. The expected unexplored squared error is at least \(1-\rho\), exactly, and the remaining term is the posterior squared error in Z divided by d. The j-coordinate density is
\[
 p_j(z)=\frac{\Gamma(d/2)}{(\pi d)^{j/2}\Gamma((d-j)/2)}
 (1-\|z\|^2/d)^{(d-j-2)/2}.
\]

## Uniform perturbations, all d

With independent uniform errors on \([-a,a]\), every posterior is a restriction of the corresponding prior to convex slabs. For \(d-i>2\), Brascamp–Lieb applied to \(p_i\) restricted by the past gives
\[
 \mathbb E\operatorname{Var}(B_iZ\mid Y_{<i})
 \le \mathbb E[(d-\|Z_{1:i}\|^2)/(d-i-2)] = (d-i)/(d-i-2).
\]
Indeed the potential Hessian is at least \((d-i-2)/(d-\|z\|^2)\) times identity. Convex restrictions follow by approximation. The elementary bound i follows from \(\mathbb E\|Z_{1:i}\|^2=i\). Take \(v_i=\min(i,(d-i)/(d-i-2))\) when defined and i otherwise.

Let \(h_k=\log[(\pi d)^{k/2}\Gamma((d-k)/2)/\Gamma(d/2)]-\tfrac{d-k-2}{2}[\psi((d-k)/2)-\psi(d/2)]\). Entropy chain rule and Gaussian maximal entropy imply
\[
 R\ \ge\ 1-\rho+\rho\,\exp(2h_k/k)/(2\pi e)\cdot
 \frac{2a^2}{\pi e\,\big(\prod_{i=1}^k(v_i+a^2/3)\big)^{1/k}}.
\]
The conditional entropy of replies given Z is exactly \(k\log(2a)\) since rows are predictable. Use the conditional entropy bound on the trace of posterior covariance. The entropy factor tends to 1 by Stirling. For fixed a and growing d the extra term tends to \(\rho\,2a^2/[\pi e(1+a^2/3)]\).

## Large c via a causal quantizer

Define \(h_2(t)=-t\log t-(1-t)\log(1-t)\) and
\[
 H_*(s)=2\sum_{j\ge1}h_2\big(\min\{1/2,e^{-(2j-1)^2s^2/2}\}\big).
\]
Given the past, compute the posterior mean m of the next true projection. Round the projection to the nearest point of \(m+2a\mathbb Z\). This is feasible and each posterior is a convex restriction. If the prior has potential Hessian bounded below by \(\lambda I\), every unit projection under such a posterior is centered sub-Gaussian with variance proxy \(1/\lambda\). This follows by applying Brascamp–Lieb to all exponential tilts and integrating twice. The entropy of the bin index is at most \(H_*(a\sqrt\lambda)\) by encoding positive and negative threshold exceedances. For a bin of probability p the squared shift of the full conditional mean is at most \(2\log(1/p)/\lambda\) by applying the same mgf bound along the shift. Squared posterior mean increments add in expectation.

* Exact sphere bound for \(m_0=d-k>2\). Apply the argument to \(Z_{1:k}\), \(\lambda=(m_0-2)/d\), to get \(R\ge 1-2\rho H_*(a\sqrt\lambda)/\lambda\).
* Gaussian bound for any \(0<\sigma<1\). Take \(G=\sqrt d\,u\sim N(0,\sigma^2 I_d)\), \(\lambda=\sigma^{-2}\), and run the quantizer under this untruncated prior, also on inputs in the unit ball. Write \(p=\Pr(\|G\|>\sqrt d)\) and \(T=\mathbb E[(1+\|G\|/\sqrt d)^2\mathbf1_{\|G\|>\sqrt d}]\). Since output is in the unit ball,
\[
 R\ge\frac{\sigma^2[1-2\rho H_*(a/\sigma)]-T}{1-p}.
\]
The algorithm can be extended arbitrarily within its action sets off the feasible transcript tree. The term T is at most \(2p+2\sigma^2\Pr(\chi^2_{d+2}>d/\sigma^2)\). Let d grow at fixed a, then let \(\sigma\uparrow1\). This gives \(\liminf R\ge1-H_*(a)\) with \(H_*(a)=O((1+a^2)e^{-a^2/2})\). The argument does not prove optimality of this exponent.
* An elementary all-d fallback uses reply zero throughout the zero-response path whenever feasible. On the simultaneous event that all those projections have magnitude at most a, the sphere prior remains antipodally symmetric. Therefore \(R\ge 1-k\Pr(\sqrt d|u_1|>a)\). In particular \(R=1\) for \(a\ge\sqrt d\).
