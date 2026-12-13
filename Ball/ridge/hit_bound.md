# What can a fixed batch learn about a second hidden axis?

Consider $1\le k<d$, $h>0$, $a,b\ge0$, $a^2+b^2=1$ and $0<t<1$. Draw a Haar orthonormal pair $(e,r)$ before the learner's private tape. Put $w=ae+br$ and
$$
 f(x)=\tfrac12\|x\|^2-h e^\top x+\tfrac32(w^\top x-t)_+^2.
$$
The origin reports zero. A private batch fixes all $k$ sites in the unit ball before seeing any paid value and may use arbitrary postprocessing. We take zero offset and exact reports, an admissible policy also for bounded reactive errors. The continuous gradient and the Hessians $I$ and $I+3ww^\top$ away from the hinge give strong convexity 1 and smoothness 4. Assume the full minimizer $he-\tfrac34(ha-t)_+w$ has norm at most one. The origin gap is $G=h^2/2-3(ha-t)_+^2/8$.

## Lower bound

Define
$$
 J(A)=\tfrac12 h^2 A-\frac{3(haA-t)_+^2}{2(1+3a^2 A)},\qquad
 \lambda(A)=\frac{3(haA-t)_+}{1+3a^2 A},\qquad
 W=\tfrac12 b^2\lambda(1)^2.
$$
Let $A\sim\mathrm{Beta}(k/2,(d-k)/2)$, $D=d-1$, $\mu=(k-1)/D$ and $p=\Pr(U_1>t)$ for $U$ uniform on the sphere in $\mathbb R^d$. **Every private batch has worst expected gap at least**
$$
 G-\mathbb E J(A)-W B.
$$
One can use the smallest applicable bound below, with natural logs.

* The cap bound works for all $k<d$.
$$
 B_{\rm cap}=kp\left[\mu+(1-\mu)\max(b^2,a^2/D)+1/D\right].
$$
* For $k<D$ the entropy bound is
$$
 B_{\rm ent}=\frac{kp}{D-k}\left[2\big(1+\log(1/p)-da^2t^2/2\big)+\log(D/k)\right].
$$
* The unconditional second moment gives $B=k/d$.

The cap probability can be replaced by any upper bound $\bar p\le \exp(-da^2t^2/2)$ in both formulas, or by any upper bound in the cap formula. Concavity gives $\mathbb E J(A)\le J(k/d)$. A correction useful at $d=128$ appears below.

## Reducing the cost to a posterior second moment

Fix the private tape. Enlarge the site span to a fixed $k$-plane with projector $P$ and give the learner $y=Pe$. Write $A=\|y\|^2$, which has the stated beta law. Let $\mathcal T$ contain $y$ and the reports, and put $m=\mathbb E[Pr\mid\mathcal T]$. Reflections fixing the plane preserve the prior and the transcript, so the conditional means of $e,r$ are $y,m$ even for an output outside the plane.

For any $v$ and $\lambda\ge0$, $\tfrac32(v-t)_+^2\ge\lambda(v-t)-\lambda^2/6$. Choose $\lambda=\lambda(A)$ before seeing the reports. The conditional expected objective at any output is bounded below by the unconstrained minimum of the resulting quadratic,
$$
 -\tfrac12\|(h-a\lambda)y-b\lambda m\|^2-\lambda t-\lambda^2/6
 =-J(A)+b\lambda(h-a\lambda)y^\top m-\tfrac12 b^2\lambda^2\|m\|^2.
$$
The cross term averages to zero since $\mathbb E[m\mid y]=0$. Monotonicity of $\lambda(A)$ leaves a charge of at most $W\mathbb E\|m\|^2$. The prior average lower bounds the worst expected gap, including after averaging over the private tape. Jensen gives $\mathbb E\|m\|^2\le\mathbb E\|Pr\|^2=k/d$.

## Cap proof

Let $H_i=\{w^\top x_i>t\}$ and $H=\bigcup_i H_i$. The mask of hits is known given $y$ and the reports, since the excess over the known quadratic part is positive exactly on a hit. On $H^c$ all reports are functions of $y$. In particular the absence of hits can itself change the posterior.

Condition on $y$ and write $\rho=\Pr(H\mid y)$. On hits, conditional Jensen charges at most $\mathbb E[1_H\|Pr\|^2\mid y]$. On the complement, use $\operatorname{Cov}(Pr\mid y)=(P-yy^\top)/D$. For any unit vector $u$, centered Cauchy–Schwarz gives
$$
 |\mathbb E[(1_H-\rho)u^\top Pr\mid y]|^2\le \rho(1-\rho)/D .
$$
Taking the supremum over $u$ and dividing by $1-\rho$ bounds the no-hit contribution $(1-\rho)\|\mathbb E[Pr\mid y,H^c]\|^2$ by $\rho/D$. If $\rho=1$ the contribution vanishes. Therefore
$$
 \mathbb E\|m\|^2\le\sum_i\mathbb E[1_{H_i}(\|Pr\|^2+1/D)] .
$$
Ignore zero sites. For $v=x_i/\|x_i\|$, condition on $z=w^\top v$. Write $r=bw-a u$ with $(w,u)$ Haar. Then
$$
 \mathbb E[(r^\top v)^2\mid z]=b^2 z^2+a^2(1-z^2)/D.
$$
By symmetry transverse to $v$, the conditional mean of $\|Pr\|^2$ is $\mu+(1-\mu)\mathbb E[(r^\top v)^2\mid z]$. Each $H_i$ depends only on $z$ and has probability at most $p$. This proves the cap bound without any assumption on site correlations.

## Entropy proof

Given $y$, $Pr$ has the law of $LZ$, where $Z$ is uniform on the sphere in $\mathbb R^D$ and $L$ is a contraction. Indeed, given the full $e$, map a uniform point of that sphere isometrically into $e^\perp$ and project. The map has row Gram matrix $P-yy^\top$ independent of the hidden part of $e$, so the projected law depends only on $y$.

Let $M$ be the hit mask. Conditional on $y$ the reports can be reconstructed from $M$ and $\Pi_M Z$, with $\Pi_m$ projecting onto the span of $L^\top x_i$ for $i\in m$. Its rank $r_m$ is at most $|m|$. Hence it suffices to bound
$\mathbb E\|\mathbb E[Z\mid y,M,\Pi_M Z]\|^2$.

For fixed $y$ and a fixed possible mask $m$, set $s=(D-k)/2>0$, $v=\Pi_m Z$, and $q(v)=\mathbb E[Z\mid y,M=m,\Pi_m Z=v]$, extended by zero where undefined. In the following integral use the sphere prior conditional only on $y$. Given $v$, the residual is uniform in the perpendicular sphere of radius $\sqrt{1-\|v\|^2}$. Consequently
$$
 \mathbb E[\exp(2s q(v)^\top Z-s\|q(v)\|^2)\mid y,v]
 \le \exp(s\|v\|^2).
$$
Indeed a sphere coordinate in $n$ dimensions has moment generating function bounded by $\exp(u^2/(2n))$ at $u$, since its even moments are $(2j-1)!!/[n(n+2)\cdots(n+2j-2)]$ and the odd moments vanish. The perpendicular term is absorbed because $2s\le D-r_m$. Complete the square on the parallel component. The right side integrates to at most $(1-2s/D)^{-r_m/2}=(D/k)^{r_m/2}$, by expanding the exponential and bounding the moments of $\|v\|^2$ by $r_m(r_m+2)\cdots(r_m+2j-2)/D^j$.

Restrict the positive integrand to $M=m$ and apply Jensen on that event. Conditional on the mask, the mean of $q(v)^\top Z$ equals the mean of $\|q(v)\|^2$. Thus
$$
 \Pr(M=m\mid y)\exp\{s\,\mathbb E[\|q(v)\|^2\mid y,M=m]\}
 \le (D/k)^{r_m/2}.
$$
Taking logs and averaging over the mask and $y$ yields
$$
 \mathbb E\|m_{\rm post}\|^2
 \le \frac{2H(M\mid y)+\mathbb E|M|\log(D/k)}{D-k},
 \qquad m_{\rm post}=\mathbb E[Pr\mid\mathcal T].
$$

To bound the conditional entropy, put $p_i=\Pr(H_i)$ and ignore sites with $p_i=0$. For $v=x_i/\|x_i\|$, the prior $v^\top y$ is $1/d$-subgaussian in variance proxy and its conditional mean on $H_i$ is at least $at$, since $\mathbb E[e\mid w]=aw$. Exponential tilting gives
$$
 D_{\rm KL}(\mathcal L(y\mid H_i)\,\|\,\mathcal L(y))\ge
 \sup_{u\ge0}\{uat-u^2/(2d)\}=da^2t^2/2.
$$
This follows by nonnegativity of relative entropy against the prior tilted proportionally to $\exp(u v^\top y)$. Thus the mutual information of $1_{H_i}$ and $y$ is at least $p_i da^2t^2/2$. Subadditivity and the binary entropy bound give
$$
 H(M\mid y)\le\sum_i p_i(1+\log(1/p_i)-da^2t^2/2).
$$
The summand increases through $p\le\exp(-dt^2/2)$ by the sphere tail bound. Together with $\mathbb E|M|\le kp$ this proves the entropy claim.

## Finite-dimensional correction and example

Take $d=2k$, $u=1/2$, $q=3a^2$ and $T=t/(ha)<u$. The subtracted penalty in $J$ is convex, with second derivative $3(ha+qt)^2/(1+qA)^3$ on $A>T$ and zero below $T$. For $A\ge T$,
$$
 J(u)+J'(u)(A-u)-J(A)
 =\frac{3(ha+qt)^2(A-u)^2}{2(1+qu)^2(1+qA)}.
$$
Elsewhere the left side is nonnegative. Restrict to $|A-u|\le u-T$ and pair $A$ with $1-A$ by symmetry. The average reciprocal denominator factor is at least $1/(1+qu)$. Writing $n=k+1$, $2A-1$ has the sphere coordinate law in $n$ dimensions. Hence
$$
 J(u)-\mathbb E J(A)\ge
 \frac{3(ha+qt)^2}{2(1+qu)^3}
 \left[\frac1{4n}-\frac{15}{64n(n+2)(n+4)(u-T)^4}\right],
$$
by charging the omitted second moment with the sixth moment.

For $(d,k,h,b,t)=(128,64,1.7,.45,.30)$ use $a=\sqrt{1-b^2}$. The minimizer's squared norm is $h^2b^2+(ha+3t)^2/16<.951$. The elementary cap estimate (archived path `README.md`) gives $kp<.021$. Since $\lambda(1)<1.078$, the cap charge is below $.00150$. Using $\log(64/.021)<8.03$, $\log(127/64)<.70$ and $da^2t^2/2>4.59$, the entropy charge is below $.000376$. Here $G-J(1/2)>.30997$ and the correction exceeds $.00265$, giving a worst expected gap **above .31224** for every private batch on this family. This is a lower bound alone. It does not establish a feedback advantage.
