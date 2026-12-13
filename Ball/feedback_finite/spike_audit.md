# Independent audit of the unknown isotropic curvature bound

The lower and upper bounds in the original [spike note](spike_new.md) check out. The deficient-rank branch admits a stronger argument. For every $k>2$ and $r=d-k>4$, the same constant $C$ gives
$$
 1/C\ \le R\ \le k/d-m^2 .
$$
Here $R$ concerns the normalized excess over the expected rank-$k$ span optimum on the isotropic slice. This does not identify the minimax absolute loss over all quadratics.

## One basis for every record

Fix the private tape. Assume Borel query and output rules, or measurable versions for which the transcript and the conditional substitutions below are defined. For analysis reveal $t$ and generate a new axis only when a query adds rank. Skip dependent sites, computing their replies from $t$ and the already generated coordinates. After the last call pad with the first available coordinate axes after orthogonalization. Early stopping can use zero queries. This is a measurable basis construction. The next axis is determined by $t$ and preceding coordinates, including when the simulation switches to padding. Conditional spherical symmetry therefore gives $q$ the first $k$ coordinates' law of a uniform sphere for each $t$. The event $D$ that all $k$ sites add rank is determined by $t,q_{<k}$, before revealing $q_k$. It is also determined by the actual record $y$.

Write $p_j=\sum_{i\le j}q_i^2$, $p=p_k$. After conditioning on $t,q$ the residual direction is uniform and the record is fixed. For an arbitrary output $X$, the expected squared error outside the constructed span is at least $\mathbb E(1-p)=1-k/d$ **before splitting branches**. The excess is thus at least the expected in-span squared error. On $D^c$ the entire record and axis $k$ are determined by $t,q_{<k}$, so the last-axis conditional squared error is at least $(1-p_{k-1})/(r+1)$. The analyst's extra information is used for this inequality only. The actual estimator on $D$ still uses just $y$.

## Full-rank posterior and information

On $D$ each site has positive innovation length $A_{ii}$. With earlier replies fixed, $|dq_i|=(t/A_{ii})|dy_i|$ under $q=W-tV$. Iterated one-dimensional substitution gives the posterior in the note without any derivative of the policy. Every record on $D$ determines the same sites and hence the same $A,b$ for all feasible $t$. There is no extra selection factor depending on $t$. With $t$ fixed, extend predictable $W_i$ by zero when no longer defined. The triangular reflection $q\mapsto W-q$ preserves Lebesgue measure by Fubini. Radial monotonicity of the spherical marginal gives the inverse-square moment bound by integrating centered-ball probabilities. In particular $V=0$ on $D$ has zero probability.

For almost every full-rank record with positive likelihood the posterior support has a nonempty interval interior. At an endpoint its density vanishes to order at least $\min(2,(r-2)/2)>1$, including coincident prior and likelihood endpoints. Thus the derivative vanishes and the score square is integrable. For posterior density $g$, integration by parts gives $\mathbb E[(t-\mathbb E[t\mid y])(\log g)'\mid y]=-1$ and $\mathbb E[((\log g)')^2\mid y]=-\mathbb E[(\log g)''\mid y]$. Conditional Cauchy–Schwarz gives the claimed $1/J$ bound for estimating $q$. The prior contribution $N=k-t^2(\log\pi)''$ is positive by completing the square in $\cot z$, and its mean is $k-1+4\pi^2/(\log4)^2$. The negative log curvature of the spherical likelihood after dividing by $\|V\|^2$ is bounded above by
$$
 B(p)=\frac{r-2}{1-p}+\frac{2(r-2)p}{(1-p)^2}.
$$
Hence $\mathbb E[\mathbf1_D J]\le \mathbb E[\mathbf1_D N/\|W-q\|^2]+\mathbb E[\mathbf1_D B]$.

## Removing the deficient-rank tail loss

Set $w=1-p_{k-1}$. Conditional on $t,q_{<k}$, $Z=q_k^2/w$ is $\operatorname{Beta}(1/2,r/2)$. Since $1-p=w(1-Z)$ and $p\ge wZ$,
$$
 \mathbb E[B(p)\mid t,q_{<k}]
 \ge \frac{r-2}{w}\mathbb E\left[\frac1{1-Z}+\frac{2Z}{(1-Z)^2}\right]
 =\frac{r-1}{w}\left(1+\frac2{r-4}\right)
 =\frac{r+1+6/(r-4)}{w}.
$$
Define $H=J$ on $D$ and $H=(r+1)/w$ on $D^c$. The preceding conditional bound and predictability of $D$ imply $\mathbb E[\mathbf1_{D^c}H]\le\mathbb E[\mathbf1_{D^c}B]$. Therefore
$$
 \mathbb E H\le \left(k-1+\frac{4\pi^2}{(\log4)^2}\right)\frac{d-2}{k-2}+\mathbb E B
 =\left(k-1+\frac{4\pi^2}{(\log4)^2}\right)\frac{d-2}{k-2}+(d-2)+\frac{2k(d-2)}{r-4}=C .
$$
The two branchwise error bounds and Jensen give excess at least $\mathbb E[1/H]\ge1/C$. Averaging over the independent private tape and then bounding the prior mean by the supremum proves the result.

## Numerical check at 128 dimensions

At $k=64$, $C=564.5794894412613$ and $1/C=0.001771229771364267$. The original Chernoff factor was $9.00450869819\times10^{-6}$, giving $0.001771197873256502$ after the tail loss. The stronger unnormalized excess lower bound is $1/(2C)=0.000885614885682134$ to displayed precision. The exact upper-bound multiplier is $m=\prod_{j=32}^{63}2j/(2j+1)$, yielding $1/2-m^2=0.001949176774530334$. The infinitesimal step justifies an infimum in exact arithmetic. No observation-noise guarantee follows from this upper bound.
