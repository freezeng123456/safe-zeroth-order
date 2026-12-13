# A finite lower bound for one private batch

[Model](../README.md) · [Original family](../batch.md#3-a-matching-hidden-direction) · [Rational certificate](shift.py)

At $d=4096$, with 2048 paid values, **every private fixed batch has worst expected objective gap above 1.02838** on the full class. The proof uses exact answers and so applies for every allowed error level. It also applies when the learner knows the prior and has unlimited computation. It gives no upper bound on the performance of a feedback method.

The key change from [the earlier finite argument](../finite.md) is to retain all transcripts, including those in which several sites see the hidden curvature. We charge the improvement from learning a transverse direction. At 4096 the bound on that charge is below .000981 even though the single-site cap estimate times the number of sites exceeds two.

| $d$ | $k=d/2$ | $t$ | $\eta$ | Strict lower bound |
|---:|---:|---:|---:|---:|
| 1024 | 512 | .1471 | .0964 | 1.01838 |
| 2048 | 1024 | .1629 | .0676 | 1.02415 |
| 3072 | 1536 | .1696 | .0554 | 1.02678 |
| 3328 | 1664 | .1708 | .0533 | 1.02725 |
| 4096 | 2048 | .1736 | .0482 | 1.02838 |
| 6144 | 3072 | .1782 | .0398 | 1.03031 |
| 8192 | 4096 | .1809 | .0348 | 1.03148 |
| 16384 | 8192 | .1862 | .0252 | 1.03376 |

These are individual finite certificates. The 2048 row leaves open a lower bound of 1.027 at that dimension.

## 1. Family and information grant

Draw a Haar orthonormal pair $(e,r)$ before the private tape. Use the parameters in the table in the same family as the asymptotic construction. Here $t$ is free to depend on dimension. Write
$$
 H=\sqrt{1-t+t^2},\qquad
 A=\frac{\sqrt{1-t}}H,\quad B=\frac tH,\qquad
 \lambda=\sqrt{\frac{1-t}{2-t}},\quad \mu=\frac1{\sqrt{2-t}},
$$
$$
 u=Ae+Br,\quad v=\lambda e+\mu r,\quad
 a=\eta+\frac{4B}{3\mu},\qquad G=A-\frac{B\lambda}{\mu}=(1-t)A.
$$
The gap function and reported objective are respectively
$$
 f(x)=2\|x-u\|^2-\frac32[(a-v^\top x)_+^2-(\eta-v^\top x)_+^2],
 \qquad f(x)-f(0).
$$
The continuous gradient and Hessians $4I$ and $4I-3vv^\top$ give the required curvature. The checker verifies $a<v^\top u=1/(H\sqrt{2-t})$. Thus $u$ is a unit minimizer with gap zero. The supplied reading is zero. At a site $x_i$ with $v^\top x_i\le\eta$ the report is $2\|x_i\|^2-4G e^\top x_i$. Call the other sites hits.

Fix the learner's tape and pad its site span to a rank-$k$ projector $P$. Reveal
$$
 R=\|Pe\|^2,\quad y=Pe/\sqrt R,\quad \delta=r^\top y,
 \qquad Y=(Pe,\delta).
$$
Null events $R\in\{0,1\}$ can be omitted. Put $z=Pr-\delta y$ and $\omega=\lambda\sqrt R+\mu\delta$. Conditional on $e$, the variable $\delta/\sqrt{1-R}$ is a sphere coordinate in dimension $d-1$. After revealing it, the rest of $r$ is uniform in the orthogonal complement of $e,y$ with radius $\sqrt{1-\delta^2/(1-R)}$. The $(k-1)$-plane $P\mathbb R^d\cap y^\perp$ lies in that complement. Consequently, even conditional only on $Y$, $z$ has the law of $L_Y Z$ for a contraction $L_Y$ and $Z$ uniform on the unit sphere in dimension $n=d-2$. One may take $L_Y$ to be the scaled coordinate projection into the $(k-1)$-plane.

Let $M$ be the hit mask. Grant the mask and all projections of $Z$ onto the span of $L_Y^\top x_i$ for $i\in M$. Given $Y$, this grant and the fixed tape reconstruct every report. Equivalently one can reveal the hit projections of $z$. Write $\mathcal T$ for all the granted information and $m=\mathbb E[z\mid\mathcal T]$. Reflections fixing the plane preserve the prior and this information. By convexity the conditional expected gap at any legal output $X$ is at least that at $PX$, by averaging the two reflected outputs. We may therefore restrict to $X=\tau y+w$ with $w\perp y$ in the plane and $\|X\|\le1$.

## 2. Posterior energy with a varying number of hits

Let $0<\alpha<1$ and let $p$ upper bound the single-site cap probability, with $p\le e^{-d\lambda^2\eta^2/2}$. We will use
$$
 \mathbb E\|m\|^2\le \mathcal B
 =\frac{kp}{\alpha n}
 \left[2\left(1+\log(1/p)-d\lambda^2\eta^2/2\right)
        +\log\frac1{1-\alpha}\right]. \tag{1}
$$
This refines the [mask entropy argument](../ridge/hit_bound.md#entropy-proof) by accounting for each mask's actual rank. All logarithms are natural.

Fix $Y$ and a possible mask $j$. Let $\Pi_j$ be the corresponding projector in $\mathbb R^n$ of rank $l\le |j|\le k<n$, let $b=\Pi_j Z$, and write $q(b)=\mathbb E[Z\mid Y,M=j,\Pi_j Z=b]$, extended by zero where undefined. Set $2s=\min(\alpha n,n-l)$. Under the prior given $Y$ alone,
$$
 \mathbb E\exp(2s q(b)^\top Z-s\|q(b)\|^2)
 \le\mathbb E\exp(s\|b\|^2)
 \le(1-2s/n)^{-l/2}.
$$
Indeed, conditional on $b$ the residual is a sphere point of radius at most one in dimension $n-l$. A unit sphere coordinate in dimension $N$ has even moments $(2i-1)!!/[N(N+2)\cdots(N+2i-2)]$ and zero odd moments. Thus its exponential moment at $x$ is at most $\exp(x^2/(2N))$. Apply this to the perpendicular component and complete the square on the parallel one. The last bound follows by expanding the exponential and using $\mathbb E\|b\|^{2i}\le l(l+2)\cdots(l+2i-2)/n^i$.

Restrict the nonnegative integrand to $M=j$ and apply Jensen there. With $\pi_j=\Pr(M=j\mid Y)>0$ and $Q_j=\mathbb E[\|q(b)\|^2\mid Y,M=j]$ this gives
$$
 2s Q_j\le 2\log(1/\pi_j)+l\log\frac1{1-2s/n}.
$$
If $l>(1-\alpha)n$, raising the left coefficient to $\alpha n$ costs at most $l-(1-\alpha)n$ because $Q_j\le1$. The extra cost fits in the log term since
$$
 l\log(n/l)+l-(1-\alpha)n\le l\log(1/(1-\alpha))
$$
by $\log x\ge1-1/x$. For smaller ranks the desired coefficient already holds. Average and use contraction to obtain
$$
 \alpha n\,\mathbb E\|m\|^2\le 2H(M\mid Y)+\mathbb E|M|\log(1/(1-\alpha)).
$$

The extra grant $\delta$ only decreases $H(M\mid Y)$ relative to $H(M\mid Pe)$. For a nonzero site with hit probability $p_i>0$, put $s_i=x_i/\|x_i\|$. We have $\mathbb E[s_i^\top Pe\mid i\in M]\ge\lambda\eta$ because $\mathbb E[e\mid v]=\lambda v$. The unconditional exponential moment of $s_i^\top Pe$ at $x$ is at most $\exp(x^2/(2d))$. Tilting the prior by this exponential and using nonnegativity of relative entropy gives a KL divergence upon a hit of at least $\sup_x(x\lambda\eta-x^2/(2d))=d\lambda^2\eta^2/2$. Hence the mutual information with the hit indicator is at least $p_i d\lambda^2\eta^2/2$. Subadditivity and binary entropy yield
$$
 H(M\mid Y)\le \sum_i p_i(1+\log(1/p_i)-d\lambda^2\eta^2/2).
$$
Each summand increases through $p$, and $\mathbb E|M|\le kp$, proving (1).

For a unit site the sphere density at $s$ is $\Gamma(d/2)(1-s^2)^{(d-3)/2}/(\sqrt\pi\,\Gamma((d-1)/2))$. The constant is at most $\sqrt{d/(2\pi)}$ by Cauchy–Schwarz on the gamma integral. Insert $s/\eta\ge1$ on the cap and integrate. Shorter sites can only decrease the probability. The checker uses
$$
 p\ \ge\ \sqrt{\frac{d}{2\pi}}\,
       \frac{(1-\eta^2)^{(d-1)/2}}{(d-1)\eta}
$$
by rounding the right side upward with $\pi>3.14$. It also verifies $d\lambda^2\eta^2/2<4$ and $p<3^{-4}$, which ensures the required monotonicity.

## 3. Controlling the negative hinge

Write $C=2-3a^2/2+3\eta^2/2$. The hinge has a negative sign. Extending its first positive-part square to the entire line and dropping the other positive term gives the pointwise lower bound
$$
 f(X)\ge C+2\|X\|^2-4G\sqrt R\,\tau
              -\frac32(\omega\tau+\mu z^\top w-\eta)^2. \tag{2}
$$
We use the following cutoffs for rare projections.
$$
 U=\tfrac12+\sqrt{14/d},\qquad
 \Omega=\lambda\sqrt U+\mu\sqrt{28U/(d-1)},\qquad D_*=4-3\Omega^2.
$$
Call $1-U\le R\le U$ and $|\delta|\le\sqrt{28U/(d-1)}$ the good event. It is measurable from $Y$. The laws of $2R-1$ and $2\|Pr\|^2-1$ are those of sphere coordinates in dimension $d/2+1$ by the beta projection law. Their one-sided tails beyond $2\sqrt{14/d}$ are at most $e^{-14}$ by the exponential moment bound. On the specified range of $R$, the two-sided conditional tail for $\delta$ is at most $2e^{-14}$. Thus the good event fails with probability at most $4e^{-14}$, and separately $\Pr(\|Pr\|^2>U)\le e^{-14}$. The checker rounds $U$ upward, preserving these bounds. It verifies $0\le\omega\le\Omega$ on the good event and $D_*>3\mu^2 U$.

Set $D=4-3\omega^2$, $L=G\sqrt R\,\omega-\eta$. Write $S=\mathbb E[zz^\top\mid\mathcal T]$ and $\rho=\Pr(\|Pr\|^2>U\mid\mathcal T)$. The conditional covariance inequality gives
$$
 mm^\top\preceq S\preceq (U+\rho)I.
$$
The second inequality follows from $\|z\|^2\le\|Pr\|^2\le1$. On the good event, minimizing the conditional expectation of (2) over unrestricted $\tau$ gives
$$
 C-2G^2R-\frac{6L^2}{D}
 -\frac{12\mu L}{D}m^\top w
 +\frac12 w^\top\left(4I-3\mu^2 S-\frac{9\mu^2\omega^2}{D}mm^\top\right)w.
$$
The quadratic term is at least
$$
 \frac{2(D-3\mu^2U)}D\|w\|^2-\frac{6\mu^2}{D}\rho .
$$
This uses $\|w\|\le1$ before relaxing the final minimization. Minimize the resulting bound over unrestricted $w$. The conditional lower bound on the good event is
$$
 C-2G^2R-\frac{6L^2}{D}-W\|m\|^2-\frac{6\mu^2}{D_*}\rho,\quad
 W=\frac{18\mu^2\max(\eta,G\sqrt U\,\Omega-\eta)^2}{D_*(D_*-3\mu^2 U)}. \tag{3}
$$

## 4. Averaging the scalar loss

Define
$$
 D_0=4-3\lambda^2/2,\qquad L_0=G\lambda/2-\eta,\qquad c_0=L_0/D_0 .
$$
On the good event,
$$
 \frac{L^2}{D}
 = 2c_0L-c_0^2D+\frac{(L-c_0D)^2}D
 \le 2c_0L-c_0^2D+\frac{(L-c_0D)^2}{D_*}=:J .
$$
On the entire space, $J\ge c_0^2(D_*-D)\ge-4c_0^2$ by completing the square. Thus $C-2G^2R-6J\le 2+24c_0^2<3$, checked in each case. Since the gap is nonnegative, (3) with $J$ replacing $L^2/D$ extends outside the good event after subtracting 3 on failures. This avoids conditioning the moments on success.

Let $V=1/[2(d+2)]$. The beta law gives $\mathbb ER=1/2$, $\operatorname{Var} R=V$. The conditional sphere law gives $\mathbb E[\delta^2\mid R]=(1-R)/(d-1)$ and $\mathbb E[\delta^4\mid R]=3(1-R)^2/(d^2-1)$, with odd moments zero. In particular $\mathbb E L=L_0$ and $\mathbb E D=D_0-3\mu^2/[2(d-1)]$. Write
$$
 L-c_0D=c_1(R-\tfrac12)+c_2\sqrt R\,\delta+c_3\delta^2,
 \quad
 c_1=G\lambda+3\lambda^2 c_0,\quad
 c_2=G\mu+6\lambda\mu c_0,\quad
 c_3=3\mu^2 c_0 .
$$
Then
$$
 \mathbb E(L-c_0D)^2=
 c_1^2 V+\frac{c_2^2(1/4-V)}{d-1}
 +\frac{3c_3^2(1/4+V)}{d^2-1}
 -\frac{2c_1 c_3 V}{d-1}
 \le M_2,
$$
where $M_2$ omits the final nonpositive term. Use (1) and $\mathbb E\rho\le e^{-14}$ in (3). The resulting unconditional lower bound is
$$
 \boxed{\displaystyle
 2-\frac32a^2-\frac{(4G-3\eta\lambda)^2}{16-6\lambda^2}
 -6\left(\frac{3c_0^2\mu^2}{2(d-1)}+\frac{M_2}{D_*}\right)
 -W\mathcal B
 -\left(12+\frac{6\mu^2}{D_*}\right)e^{-14}.}
$$
Here the first three terms equal $C-G^2-6L_0^2/D_0$. The bound holds for each fixed tape. Averaging over the tape and then taking the worst fixed objective proves the minimax claim without selecting a function in response to private randomness.

## Reproduction

Run **python3 shift.py** with assertions enabled. The checker encloses square roots by integer square roots, uses positive partial sums of the exponential series to bound logarithms and $e^{-14}$, and sets $\alpha=.93$. For the 4096 row it checks a central term above $1.029552522$, a scalar correction below $.000177848$, $\mathcal B<.008307412$, $W<.118076209$ and an adverse-event correction below $.000010861$. The certificate takes the final comparison before display rounding.
