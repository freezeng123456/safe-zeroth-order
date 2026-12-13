# A uniform finite-dimensional bound for growing numbers of blocks

[Update and interpolation proof](extrapolate.md) · [Constant checks](extrapolate_noise_check.py)

The projected-gradient rule from [the exact block analysis](extrapolate.md) can use an increasing number of blocks even when the errors react to the current probe. Its noise penalty is **uniform in the block count**. This uses fresh orthogonal directions and a coupling to a capped noiseless trajectory. The change from an earlier measurement error affects later steps only through the gradient projected onto a fresh subspace.

## Statement

Let $k=\lfloor d/2\rfloor$, $1\le n\le k/2$, and split the $k$ calls as evenly as possible among $n$ blocks of sizes $b_j$. Write $b_{\min}=\lfloor k/n\rfloor$. For $c>0$ put $\bar c=c$, and for $c=0$ put $\bar c=d^{-2}$. Assume $\bar c\le0.02985$. Define
$$
\begin{aligned}
 H&=\frac{b_{\min}}{b_{\min}-1}\frac{d}{d-2},\qquad
 p_d=\min\{1,1210/d,4e^{-d/1260}\},\\
 U_{d,n}&=1.021518544+\frac{2n+1}{d}+\frac{0.263}{n}.
\end{aligned}
$$
For every fixed admissible clean function and causal error rule with site errors bounded by $c/\sqrt d$, the expected objective gap is at most
$$
 \boxed{\min\left\{8,\left[\sqrt{U_{d,n}+8p_d}+\sqrt{2H\bar c}\right]^2\right\}.} \tag{1}
$$
The exact recursion value $2(1-S_0)$ from Section 1 below can replace $U_{d,n}$. With exact values the $\bar c$ term may be removed in the infimum by making the probing radius arbitrarily small. If $n\to\infty$ and $n=o(d)$, then $H\to1$. In particular, the worst expected gap with $n$ of order $\sqrt d$ is bounded above by $1.021518544+O(d^{-1/2}+\sqrt{c_d})$ for $c_d\to0$. No condition coupling $c_d$ to the number of blocks is needed.

**Implementation.** The current point $z$ is orthogonal to the unused space $Z$. In block $j$ draw a fresh Haar frame of $b_j$ orthonormal vectors $a_i$ in $Z$. At radius $\eta=\sqrt{2\bar c/3}$ read $y_i$ at $z+\eta a_i$, then update
$$
 z\gets \Pi_{0.99}\left(z-\frac{\beta_j}{4\eta}\sum_i(y_i-\bar y)a_i\right).
$$
Here $\Pi_{0.99}$ projects onto the ball of radius $0.99$, and $\bar y$ is the block mean. Remove the centered span of the frame from $Z$. Its projector $Q_j$ has rank $r_j=b_j-1$. The cap and $\eta^2\le1-0.99^2$ keep every query in the unit ball. The implementation begins at the origin and uses no additional anchor readings.

## 1. Finite-dimensional ideal bound

Suppress $j$ for the current block and let $m=\dim Z$, $t=m/d$, $\rho=r_j/m$. Use the **actual** rank fractions in [the backward recursion](extrapolate.md#3-backward-recursion-for-the-multipliers), solving the scalar equation there at equality. The unused dimension at the end is $m_f=d-k+n$. Thus the fraction still to be measured is $s=1-m_f/m\le1/2$. With $S_+$ the guarantee immediately after the current block, put
$$
 T=(1-\rho)S_+,\quad q=T+\rho,\quad
 \delta=\beta-1=\frac{q}{C(\lambda)-q},\quad
 C(\lambda)=\tfrac43\frac{2-\lambda}{1-\lambda},\quad
 \lambda=\frac{\rho\beta\delta}{\rho\beta+T}.
$$
The current guarantee is $S=T+\rho(1-\delta^2)$. This starts from zero at the end. In particular $q\le s$, $C\ge8/3$, and
$$
 1\le\beta\le\frac1{1-3s/8}\le\frac1{5/8+3/(16t)}\le\frac{16}{13}. \tag{2}
$$
The ideal, uncapped iterates take steps $-\beta Q_j\nabla f(z)/4$. Their expected gap is at most $2(1-S_0)$ by the interpolation proof. This calculation uses the clean smooth strongly convex function on its whole domain. Only the capped value algorithm needs query access.

To compare to the limit, let $g(x)=(x/(8/3-x))^2$, $P(x)=1-x-g(x)$, and let $Y$ solve $(1-s)Y'=P(Y)$ with $Y(0)=0$. On $[0,1/2]$, $0\le g'\le M=576/2197<0.263$. The solution is increasing, $Y'\le1$ and $Y''=-g'(Y)Y'/(1-s)\le0$. With $s_+=(s-\rho)/(1-\rho)$, concavity gives
$$
 Y(s)\le Y(s_+)+\rho P(Y(s_+)).
$$
Since $\delta^2\le g(q)\le g(S_+)+M\rho$, the block guarantee satisfies
$$
 S\ge S_++\rho P(S_+)-M\rho^2.
$$
The map $x\mapsto x+\rho P(x)$ is increasing with derivative at most $1-\rho$ on this interval. Thus the positive deficit $(Y(s)-S)_+$ is at most $(1-\rho)(Y(s_+)-S_+)_++M\rho^2$. Induction yields a deficit of at most $Ms\max_j\rho_j$, since $s=\rho+(1-\rho)s_+$. At the beginning $s_0=(k-n)/d$ and $\max_j\rho_j\le1/n$. Using [the rational certificate](extrapolate.md#5-the-limit-through-increasingly-many-blocks) for $Y(1/2)$ proves $2(1-S_0)\le U_{d,n}$.

## 2. Uniform control of the ideal radius

We show that the uncapped ideal path leaves the radius-$0.99$ ball with probability at most $p_d$. This estimate uses neither the values nor the errors. If $u=0$, all ideal iterates vanish. Otherwise normalize the ideal point $z$, minimizer $u$ and step vector $v=-\Pi_Z\nabla f(z)/4$ by dividing all three by the original $\|u\|$. We use the same letters for these scaled quantities. Thus $\|u\|=1$, $z'=z+\beta Qv$, and the [curvature interval](extrapolate.md#4-feasibility-and-legal-value-queries) implies
$$
 \|v-5u_Z/8\|\le3\|u-z\|/8.
$$
Define $U=\|u_Z\|^2/t$, $D=\|u-z\|^2$, $N=\|z\|^2$. Use the following stopping rule solely in the proof. Stop at the first block boundary where $|U-1|>0.14$ or $D>1.14$. For steps before stopping, $\|u_Z\|^2\ge0.86/2$ and
$$
 \|\beta v-u_Z\|\le(1-5\beta/8)\|u_Z\|+(3\beta/8)\sqrt{1.14}\le\|u_Z\|.
$$
Consequently the distance increment
$$
 \Delta D=\|Q(\beta v-u_Z)\|^2-\|Qu_Z\|^2
$$
has nonpositive conditional mean. The norm increment $\Delta N=\|Q\beta v\|^2$ has conditional mean $\rho\|\beta v\|^2$. While active we have $\|\beta v\|^2\le(16/13)^2(5/8+3\sqrt{1.14}/8)^2<1.6$. For the sum of the means we use the sharper time-dependent bound
$$
 \frac{\beta\|v\|}{\sqrt t}\le\sqrt{1.14}
 \frac{5/8+3/(8\sqrt t)}{5/8+3/(16t)}\le\sqrt{1.14}\frac{16}{13}.
$$
The last inequality reduces to $(x-1)(8x-5)\ge0$ with $x=1/\sqrt t$. Summing with $\rho t=r_j/d$ shows that the predictable total norm growth is at most $1.14(16/13)^2/2<0.864$.

Write $M_D,M_N$ for the sums of the stopped increments of $D,N$ after subtracting their conditional means. Then cap failure requires at least one of the following events,
$$
 \max|U-1|>0.14,\qquad \max M_D>0.14,\qquad \max M_N>0.116. \tag{3}
$$
Here $U$ follows the whole sequence of Haar frames even after stopping. This implication uses $0.99^2-0.864>0.116$. The cap is in original units, so control in the normalized units suffices.

### Polynomial tail

The mass $U$ is a martingale with initial value 1 and final variance at most $2/(d+2)$ by the Haar projection moments and $m_f/d\ge1/2$. For a fixed unit vector in the current $m$-space the variance of its squared projection onto a Haar rank-$r_j$ subspace is $2\rho(1-\rho)/(m+2)\le4\rho/d$. Conditional variance of each increment of $M_D$ is at most $16\rho/d$ by the triangle inequality in mean square. For $M_N$ it is at most $4(1.6)^2\rho/d$. Since $\sum\rho\le\log(d/m_f)\le\log2<0.7$, the maximal inequality for squared martingales and a union bound give
$$
 \mathbb P(\text{cap failure})\le
 \frac1d\left[\frac{2+16(0.7)}{0.14^2}+\frac{4(1.6)^2(0.7)}{0.116^2}\right]<\frac{1210}{d}.
$$

### Exponential tail

For a squared unit-vector projection $X$ onto a Haar fraction $p$ of an $m$-space, write $L(\theta)=\log\mathbb E e^{\theta(X-p)}$. The beta density with parameters $mp/2,m(1-p)/2$ gives by integration by parts
$$
 L'(\theta)=\frac{2\theta}{m}\mathbb E_\theta[X(1-X)],
$$
where the expectation uses the exponentially tilted law. This yields $L(\theta)\le\theta^2/(4m)$ by $X(1-X)\le1/4$. It also implies
$$
 L(\theta)\le\frac{p\theta^2}{m-2|\theta|},\qquad 2|\theta|<m.
$$
For $\theta\ge0$ use $L'\le(2\theta/m)(p+L')$ and integrate. For $\theta<0$ the inequality reverses and $L'\ge 2\theta p/m$, which suffices.

Apply the first bound to $U_{\rm final}=X/(m_f/d)$ where $m=d$. The exponential maximal inequality for each sign of $U-1$ yields $2\exp(-d\,0.14^2/4)$ for the first probability in (3). For $M_D$, conditional Cauchy–Schwarz applied to the two centered quadratic terms at arguments $\pm2\theta$ and the second bound give a conditional log moment bound $8\rho\theta^2/(d-8\theta)$ per active increment. For $M_N$ the bound is $2(1.6)^2\rho\theta^2/(d-4(1.6)\theta)$. Summing these bounds gives $C\theta^2/(d-b\theta)$ with $(C,b)=(8(0.7),8)$ and $(2(1.6)^2(0.7),4(1.6))$, respectively.

For each martingale the exponential maximal inequality with $\theta=dx/(2C+bx)$ bounds its upper crossing probability at $x$ by $\exp[-dx^2/(4C+2bx)]$. Using $x=0.14,0.116$ in order proves that the sum of the three probabilities in (3) is at most $4e^{-d/1260}$. This completes the claim for $p_d$.

## 3. Coupling the noisy and capped ideal iterations

Return to original units. The capped ideal iteration uses exact projected gradients and the same radius-$0.99$ cap as the implementation. Its expected gap is at most $U_{d,n}+8p_d$ by coupling to the uncapped iteration until the first cap failure. Every capped point has gap at most 8.

Consider the estimate at the current **noisy** point conditional on its past. For a unit vector $a\in Z$ define
$$
 R(a)=f(z+\eta a)-f(z)-\eta\nabla f(z)^\top a-5\eta^2/4.
$$
As a function on the unit sphere of $Z$ this has gradient norm at most $3\eta^2/2$, by centering the Hessian interval at $5/2$. The sphere Poincaré inequality gives $\operatorname{Var}R(a)\le(3\eta^2/2)^2/(m-1)$. The sum of squared centered residuals over the $b_j$ columns is at most the sum of squared deviations from the common population mean. This only requires identical marginals. The centered error vector has Euclidean norm at most $\sqrt{b_j}c/\sqrt d$ pointwise, regardless of dependencies within the block. Consequently the root mean squared error of the estimated projected negative gradient divided by four is at most
$$
 \frac{\sqrt{b_j}}{4\eta}\left(\frac{3\eta^2}{2\sqrt{m-1}}+\frac{c}{\sqrt d}\right)
 \le \frac{\sqrt{6\bar c}}4\sqrt{\frac{b_j}{m-1}}
 \le\sqrt\rho\,E,\qquad E=\frac{\sqrt{6H\bar c}}4.
$$
The last inequality uses $m\ge d/2$. Only the current block's frame must be fresh conditional on the preceding transcript.

Couple the capped ideal and implemented paths on the same frames. Let $L_j$ be the root mean squared distance between the two points before block $j$. Their difference lies in $Z^\perp$. The smooth gradient difference projected onto $Z$ and divided by four has norm at most $3/8$ times the current distance, again by centering the Hessian. Its subsequent projection by $Q$ multiplies the mean square by $\rho$ conditional on the past. Orthogonality of the fresh increment to the old difference and nonexpansiveness of radial projection imply
$$
 L_{j+1}^2\le L_j^2+\beta_j^2\rho_j(3L_j/8+E)^2.
$$
With $(x+y)^2\le2x^2+2y^2$, $L_0=0$, $\beta_j\le16/13$, $\sum\rho_j\le\log2$, and $a=3/8$, we obtain
$$
 L_n^2\le\frac{E^2}{a^2}\left(2^{2a^2(16/13)^2}-1\right)
 =\frac83H\bar c\,(2^{72/169}-1)\le H\bar c.
$$
Finally, for a 4-smooth function with minimum zero, $\|\nabla f(x)\|^2\le8f(x)$. The smoothness upper bound and Cauchy–Schwarz imply
$\mathbb E f(Y)\le(\sqrt{\mathbb E f(X)}+\sqrt{2\mathbb E\|Y-X\|^2})^2$
for any coupled points $X,Y$. This proves (1).
