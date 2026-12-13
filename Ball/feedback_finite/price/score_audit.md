# Independent check of the ideal two-score experiment

**Verdict.** For every deterministic finite $W\ge0$, including sequences diverging arbitrarily quickly, the proposed bound holds. The same proof conditions on any independently randomized, revealed $W$. The target remains the full rank-$k$ vector in the deficient experiment.

Let $k=d/2$, $d>8$, $q$ the first $k$ coordinates of a uniform unit vector, $p=\|q\|^2$, $r=\beta/\lambda$, $D=p+r(1-p)$ and $X=q/D$. Draw $\lambda,\beta$ independently of each other and the sphere from $L+\delta U$ with $L=5/2$, $\delta=d^{-1/3}$ and density $\cos^2(\pi u/2)$ on $[-1,1]$ for $U$. In either log coordinate $\theta=\log\lambda$, $\rho=\log\beta$, the prior information is
$$
 J=\mathbb E[1-\pi(L/\delta+U)\tan(\pi U/2)]^2
 =\pi^2 L^2/\delta^2+\pi^2/3+1=o(d).
$$

Given $Y=\lambda q-\beta W e_k$, the likelihood is proportional to $\lambda^{-k}(1-p)_+^{(d-k-2)/2}$ evaluated at $q=(Y+\beta W e_k)/\lambda$. The two likelihood scores are
$$
 -k+(d-k-2)p/(1-p),\qquad -(d-k-2)rW q_k/(1-p).
$$
They are orthogonal by sign symmetry. From $p\sim\mathrm{Beta}(k/2,(d-k)/2)$ and $\mathbb E[q_k^2\mid p]=p/k$, the total information for the joint density of data and log parameters is diagonal with entries
$$
 I_k+J,\quad HW^2+J,\qquad
 I_j=\frac{2j(d-2)}{d-j-4},\qquad
 H=\frac{(d-k-2)(d-2)}{d-k-4}\mathbb E r^2 .
$$

Use the data-measurable orthonormal pair $(Y_{1:k-1}/\|Y_{1:k-1}\|,0)$ and $e_k$. Its null event is immaterial. The target coordinates are $T=(h,q_k)/D$ for $h=\|q_{1:k-1}\|$. At fixed data, $q_\theta=-q$, $q_\rho=rW e_k$. Differentiation and cancellation of odd terms give
$$
 \mathbb E[\partial_\theta T]=(-A,0),\qquad
 \mathbb E[\partial_\rho T]=(-B,CW),
$$
$$
 A=\mathbb E\frac{hp(2r-1)}{D^2},\quad
 B=\mathbb E\frac{hr(1-p)}{D^2},\quad
 C=\mathbb E\left[\frac rD-\frac{2r(1-r)q_k^2}{D^2}\right].
$$
For a joint score $S_i$, integration by parts gives $\mathbb E[(\widehat T-T)S_i]=\mathbb E[\partial_i T]$. The prior and likelihood vanish at their respective support boundaries, including the moving sphere boundary. All scores are square integrable, so the identity for bounded estimators extends by truncation to finite risk. Projecting the error onto both orthogonal scores gives
$$
 \mathbb E\|\widehat X-X\|^2\ge
 \frac{A^2}{I_k+J}+\frac{B^2+C^2W^2}{J+HW^2}
 \ge \frac{A^2}{I_k+J}+\min\{B^2/J,C^2/H\}.
$$
Now $r\to1$ uniformly, $p\to1/2$ in probability and $q_k\to0$ in mean square. By bounded convergence $A,B\to1/(2\sqrt2)$ and $C\to1$. Since $I_k/d\to2$ and $H/d\to1$, this proves $(17/16-o(1))/d$ uniformly. The transverse $B$ term is essential when $W$ is small.

**Rank deficiency.** Reveal $\beta$ and $\lambda q_{1:k-1}$. The missing sign alone costs $\mathbb E[q_k^2/D^2]=(1+o(1))/d$. For the transverse component one may additionally reveal $\lambda q_k$, reducing to the full observation $\lambda q$ with known $\beta$. The $\theta$ score alone then gives $A^2/(I_k+J)$. The two separate bounds add by orthogonality. This avoids differentiating a target containing a latent coordinate under the marginal likelihood.

**Finite-dimensional countercheck.** At $d=128$, $J/d\simeq12.27$. Even the actual Bayes risk for $W=0$ is small. Take $\widehat X=Y/L$ and write $M=p\lambda+(1-p)\beta$. Since $X=\lambda q/M$, conditioning on $p$ gives
$$
 d\,\mathbb E\|\widehat X-X\|^2
 \le \frac{d\delta^2}{L^2}\left(\frac{L+\delta}{L-\delta}\right)^2
 \left(\frac13-\frac{2}{\pi^2}\right)\frac{d+4}{4(d+2)}
 <0.037 .
$$
The last two factors are $\operatorname{Var}(U)$ and $\mathbb E[p(p^2+(1-p)^2)]$. A stronger inequality alone cannot rescue this prior at 128. The ideal experiment also requires a separate comparison for data-dependent offsets or nonlinear distortions of exact replies.
