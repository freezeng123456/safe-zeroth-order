# The cost of capping a feedback step

[Recursion](../extrapolate.md) · [Noisy coupling](../extrapolate-noise.md) · [Exact arithmetic](cap_check.py) · [Output](cap.log)

For the full smooth class, the [finite-dimensional recursion](../extrapolate-noise.md#1-finite-dimensional-ideal-bound) can run **directly on capped iterates**. Let $d\ge128$, with positive block ranks summing to at most $\lfloor d/2\rfloor$. Use a fresh Haar subspace of each prescribed rank inside the remaining space. If the ideal update is capped at radius $b$ after each block, its expected clean objective gap is at most
$$
 \big[2(1-S_0)+\epsilon_b\big]\|u\|^2,
 \qquad
 \epsilon_{.99}=8\cdot10^{-13},\qquad
 \epsilon_{.999}=6\cdot10^{-14}.
$$
This bound needs no probability estimate for the event that the *iterate* hits the cap. The tiny surcharge bounds the **expected sum of positive increases in the proof's potential** due to projection, in objective units. It does not bound how frequently projection happens or its effect on the realized objective relative to another algorithm.

## 1. One projection

Use the notation of [the interpolation proof](../extrapolate.md#2-the-interpolation-inequality-can-be-reused), in which $F=(f-f(u))/2$ and $w'=w-\lambda m$. Write $P$ for the cumulative used projector **including** the present block, $y$ for the proposed update in its range and $z'=\Pi_b y$ for the radial projection. In the next potential
$$
 K'+\|z'\|^2-2w'^\top z'-S_+\|(I-P)w'\|^2,
$$
only the middle two terms depend on the projection. If $y=(b+h)e$ with $h>0$ and $e$ unit length, the change is
$$
 2h(e^\top Pw'-b)-h^2\ \le\ (\|Pw'\|-b)_+^2.
$$
With no clipping the same inequality holds. Thus one can take the conditional expectation of the ordinary one-step inequality plus this charge at the actual capped anchor, and sum over blocks. A factor of two converts the accumulated charges to the objective gap. The unprojected proposal need never be evaluated. This argument still bounds the projection term on a perturbed path, provided the steps stay in the used span. One must account separately for the error in forming the proposal.

## 2. The weights in the potential

Since $w'=(1-\lambda)w+\lambda v(z)$ for $v(z)=z-\nabla f(z)/4$ and $w_0=u$, the total weight on old and current $v$'s is $\alpha=1-\prod_{i\le j}(1-\lambda_i)$. We claim $\alpha\le.28$ throughout.

For the equality recursion put $A=8/3$, $\theta=\lambda/(1-\lambda)$, $q=\rho+T$, $\delta=\beta-1$, and $s=1-t_f/t$, where $t$ and $t_f$ are the current and final unused fractions of the original dimension. Then $0<q\le s\le1/2$, $C=A+4\theta/3$, $\delta=q/(C-q)$ and
$$
 \lambda=\frac{\rho\beta\delta}{\rho\beta+T}
         =\frac{\rho\beta}{C-q+\rho},\qquad
 \theta=\frac{\rho\beta}{C-q-\rho\delta}.
$$
Here $\lambda\ge\rho\delta/q$ since $\rho\beta+T\le\beta q$. Hence $4\theta/3\ge\rho\delta$ and $\theta\le\rho A/(A-s)^2$. With $\Delta t=t\rho$, each term of $\sum -\log(1-\lambda)$ is bounded by
$$
 \theta\le \Delta t\,\frac{24t}{(5t+3t_f)^2}.
$$
The integrand decreases for $t\ge t_f$. Since $t_f\ge1/2$, summing gives
$$
 -\log(1-\alpha)\le
 \int_{1/2}^1\frac{24t}{(5t+3/2)^2}\,dt
 =\frac{24}{25}\left(\log\frac{13}{8}+\frac3{13}-\frac38\right)
 < -\log(.7205).
$$
This proves the claim. The [rounded checker](../extrapolate_check.py) also works for up to $2\cdot10^{11}$ blocks. For each actual rounded tail $T$, compare with the local equality root using that same $T$. Rounding $\delta$ up by at most $10^{-15}$ increases $\lambda$ by at most $2\cdot10^{-15}$ because the first displayed rational formula has derivative at most $1+\delta/(1+\delta)$ in $\delta$. The total product changes by at most the sum of those increases. Alternatively check the product bound directly for any proposed weights.

## 3. Projecting the past gradients

Put $p=\|Pu\|$. Every earlier anchor $z$ lies in the range of $P$ and has norm at most $b$. By the centered curvature interval,
$$
 \left\|v(z)-\frac{5u+3z}{8}\right\|\le\frac38\|u-z\|.
$$
Thus with $B_b(p)=\sqrt{(25p^2+24b^2+15)/40}$,
$$
 \begin{aligned}
 \|Pv(z)\|^2
 &\le \frac{(\|5Pu+3z\|+3\|u-z\|)^2}{64}\\
 &\le \frac{\|5Pu+3z\|^2+15\|u-z\|^2}{40}\\
 &=\frac{25p^2+24\|z\|^2+15\|u\|^2}{40}
 \le B_b(p)^2 .
 \end{aligned}
$$
Weighted Cauchy–Schwarz cancels the cross terms exactly. Since $B_b(p)\ge p$ and $0\le B'_b(p)\le1$ on $[0,1]$,
$$
 \|Pw'\|\le .72p+.28 B_b(p).
$$
The right side is increasing and 1-Lipschitz. It is below $b$ at $p_0=.903$ for $b=.99$, or $p_0=.912$ for $b=.999$. The charge is therefore at most $(p-p_0)_+^2$. In particular it vanishes whenever $\|u\|\le p_0$.

## 4. Sum over all ranks once

For $u\ne0$ let $X=\|Pu\|^2/\|u\|^2$, $x_0=p_0^2$. Then
$$
 (p-p_0)_+^2\le \|u\|^2\frac{(X-x_0)_+^2}{4x_0}.
$$
At cumulative rank $r$, $X$ has density $g_r$ of $\mathrm{Beta}(r/2,(d-r)/2)$. This uses only the fixed minimizer and the fresh Haar draws. One can also expose an ordered Haar frame sequentially and bound by the sum over all eligible cumulative ranks. Independence across ranks is unnecessary.

For $x\ge x_0>.8$ and $1<r\le d/2$,
$$
 \frac{g_{r-1}(x)}{g_r(x)}
 \le \sqrt{\frac{1-x}{x}}<\frac12,
$$
because the beta normalizer $\mathrm{B}(r/2,(d-r)/2)$ decreases up to the midpoint by convexity and symmetry of its logarithm. This also gives $g_{\lfloor d/2\rfloor}\le g_{d/2}$ there for odd $d$. The sum over distinct eligible ranks is bounded by $2g_{d/2}$. Incorporating the factor of two for the gap, the total surcharge divided by $\|u\|^2$ is bounded by
$$
 \frac{1}{x_0}\,\mathbb E_{X\sim\mathrm{Beta}(d/4,d/4)}(X-x_0)_+^2.
$$
For larger symmetric shape parameters, the density ratio to the smaller shape decreases on $[1/2,1]$, and both densities integrate to $1/2$ there. Hence this upper partial moment decreases with dimension. At $d=128$ it is a polynomial integral. Expanding $x^{31}$ in powers of $x-x_0$ yields the exact bound
$$
 \frac{1}{x_0\,\mathrm B(32,32)}
 \sum_{i=0}^{31}\binom{31}{i}x_0^{31-i}
 (1-x_0)^{34+i}\,\mathrm B(i+3,32).
$$
The [rational checker](cap_check.py) verifies the two constants above. When $u=0$ the projection charges vanish directly.

## 5. Legal value queries

For the centered estimator of [the noisy recursion](../extrapolate-noise.md#3-coupling-the-noisy-and-capped-ideal-iterations), use $\eta^2\le 1-b^2$. The same nonexpansive coupling applies, replacing $U_{d,n}+8p_d$ under the first square root there by $[2(1-S_0)+\epsilon_b]\|u\|^2$. The chosen radius $\eta=\sqrt{2\bar c/3}$ requires $\bar c\le.02985$ at $b=.99$ or $\bar c\le.0029985$ at $b=.999$. Centering still costs one direction per block. With exact readings one may use the supplied value at zero to avoid this cost in the first block. The projection bound itself does not recover a direction or reduce the noise of a gradient estimate.
