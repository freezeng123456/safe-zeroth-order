# Feedback with finite, noisy function values

[Model](../README.md) · [Interpolation](../extrapolate.md) · [Cap cost](cap.md) · [Rational checker](noise.py) · [Exact parameters and output](noise.log)

For every fixed 1-strongly convex, 4-smooth objective with minimizer in the unit ball and every causal error rule, the following are upper bounds on the expected clean objective gap. Each plan fixes its radii using the displayed design level $c_*$ and works throughout $0\le c\le c_*$. The supplied value at the origin may itself be in error.

| Dimension | Paid calls by block | Measured rank | $c_*$ | Gap at most |
|---:|:---|---:|---:|---:|
| 2,048 | 208, 197, 192, 197, 230 | 1,020 | .00000112 | 1.029039849607 |
| 4,096 | 293, 289, 279, 273, 275, 291, 348 | 2,042 | .000059 | 1.028373481586 |

Both plans pay exactly $d/2$ queries. These are sufficient noise levels. They do not establish the largest possible levels over all designs.

The first block tilts the frame so the unknown common offset affects a single well-measured direction. At this block the expected linear cost of that offset is zero. The subsequent blocks remove the offset by centering. We charge measurement errors directly in the interpolation potential at the current noisy anchor, without following a second trajectory.

## 1. Sites and updates

At the current point $z$ let $Z$ be the unused space, $m=\dim Z$, $b$ the block size, $A$ a fresh Haar orthonormal $b$-frame in $Z$, and $J=\mathbf1\mathbf1^\top/b$, $C=I-J$. Start with $z=0$, $Z=\mathbb R^d$. Write $\eta=t\sqrt{c_*}$ where the [log](noise.log) gives every $t$ and step multiplier $\beta$ exactly.

For the first block let $h^2=.047$ at 2,048 and $.126$ at 4,096. Put
$$
 M=\sqrt{\frac{b(1-h^2)}{b-1}}\,C+h\sqrt b\,J,
 \quad D=M^{-1},\quad Q=AA^\top,\quad r=b.
$$
For all later blocks use $M=I$, $D=C$, $Q=ACA^\top$, $r=b-1$. Query the $b$ sites $z+\eta a_i$, where $a_i$ are the columns of $AM$. Each has unit direction because the diagonal of $M^2$ is one. For the vector $Y$ of reported values set
$$
 \widehat g=-\frac{1}{4\eta}AD\left(Y-\frac54\eta^2\mathbf1\right),
 \quad z\leftarrow\Pi_{.99}(z+\beta\widehat g),
 \quad Z\leftarrow Z\cap\ker Q .
$$
Here $\Pi_{.99}$ is projection onto the ball of radius .99. Return the last $z$. No values are read at intermediate anchors. The steps lie in the measured subspace. The next directions are perpendicular to the current point and $\eta^2\le1-.99^2$, so all calls are legal. In each block $Q$ is Haar of rank $r$ conditional on the past.

## 2. Two conditional error bounds

Write $\rho=r/m$, $v=z-\nabla f(z)/4$ and $e=\widehat g-Qv$. Use conditional expectations given the past. For any past-measurable vector $w$ we need
$$
 \mathbb E\|e\|^2\le E_2,\qquad
 \mathbb E\langle e,w\rangle\le E_1\sqrt\rho\,\|\Pi_Zw\|.
$$
Let
$$
 a=\frac{3\eta}{2\sqrt{m-1}},\qquad
 l=\frac{c_*}{\eta\sqrt d},\qquad
 K=\|D\|_{\rm op},\qquad
 H=\frac45\sqrt{\frac m{m-1}}.
$$
Initially $K^2=(b-1)/(b(1-h^2))$ since $h^2\ge1/b$. Later $K=1$. The following bounds suffice,
$$
 E_1=\frac{K\sqrt b}4(a+Hl),\qquad
 E_2=\frac{K^2 b}{16}(a+l)^2+
 \begin{cases}
 (3\eta/4+l)(3\eta/4+3l)/(16h^2)&\text{first block},\\
 0&\text{later blocks}.
 \end{cases} \tag{1}
$$

Indeed, the directional remainder
$$
 R(a_i)=\frac{f(z+\eta a_i)-f(z)}\eta-\nabla f(z)^\top a_i-5\eta/4
$$
has magnitude at most $3\eta/4$. Its variance is at most $a^2$ by [spherical Poincaré](../bounds.md#center-the-readings-to-cancel-a-common-unknown-offset), since each direction is marginally uniform in $Z$ and the centered gradient is $3/2$-Lipschitz. Subtract its common conditional mean $\mu$ for analysis. The centered remainder contributes RMS at most $K\sqrt b\,a/4$. Since this error is in the range of $Q$, Cauchy–Schwarz and $\mathbb E Q=\rho\Pi_Z$ give its contribution to $E_1$. The site errors contribute norm at most $K\sqrt b\,l/4$.

For their linear term use $|e_i^{\rm site}|\le c_*/\sqrt d$ before averaging. Column $i$ of $AD$ is a uniform direction of length $\|D_i\|$, where $D_i$ is column $i$ of $D$. A coordinate of a uniform unit vector in $m$ dimensions has mean absolute value
$$
 \frac{\Gamma(m/2)}{\sqrt\pi\,\Gamma((m+1)/2)}
 \le \sqrt{\frac{2}{\pi(m-1)}}<\frac{4/5}{\sqrt{m-1}}.
$$
The first inequality is Cauchy–Schwarz on the gamma integral. Because $\sum_i\|D_i\|\le\sqrt{b r}\,K$, the expected linear contribution is at most $K\sqrt b\,Hl\sqrt\rho\,\|\Pi_Zw\|/4$. This bound allows each error to react to its own site.

Finally, centering eliminates $f(z)/\eta+\mu$ in every later block. Initially $|f(0)|\le c_*/\sqrt d$. The offset contribution is
$$
 -\frac{\mu+f(0)/\eta}{4h}\frac{A\mathbf1}{\sqrt b}.
$$
This term has mean zero, so it contributes nothing to $E_1$. Its expected inner product with the centered remainder is zero as well, because $\mathbf1^\top D$ is proportional to $\mathbf1^\top$ and each centered remainder has mean zero. The absolute component of the site-error vector after estimation along $A\mathbf1/\sqrt b$ is at most $l/(4h)$. Adding the squared offset and twice this worst cross term gives exactly the extra term in (1).

## 3. Charge the errors at the same anchor

Use the [interpolation state](../extrapolate.md#2-the-interpolation-inequality-can-be-reused) $(K_0,w,R_0)$, with $K_0$ denoting its scalar potential term and $R_0=u-w$. Put $m_0=w-v$, $w'=w-\lambda m_0$, $\delta=\beta-1$. The scalar updates as in that proof,
$$
 K_0'=K_0-2\lambda m_0^\top z-\tfrac43\lambda(2-\lambda)\|m_0\|^2.
$$
Use the potential $K_0+\|z\|^2-2w^\top z-S\|\Pi_Zw\|^2$ in half-gap units. Before projection, the proposal $z+\beta(Qv+e)$ contributes the extra amount
$$
 2\beta\langle e,\beta v-w'\rangle+\beta^2\|e\|^2 .
$$
The vector $\beta v-w'$ is fixed given the past. By (1) and Young's inequality the conditional expectation is at most
$$
 \gamma\rho\|\Pi_Z(\beta v-w')\|^2+
 \beta^2(E_2+E_1^2/\gamma)
$$
for any $\gamma>0$. Meanwhile the noiseless squared proposal term equals
$\rho\|\Pi_Z(\beta v-w')\|^2-\rho\|\Pi_Z w'\|^2$
after taking expectation. Thus the only change to the completed square is a multiplier $L=1+\gamma$.

Work backward from $S_+=0$. Write $q=\rho+(1-\rho)S_+$. Expanding the one-block change from the first three terms of the potential gives coefficients $-S,2B,D_0$ on $\|\Pi_Z w\|^2,\langle\Pi_Zw,\Pi_Zm_0\rangle,\|\Pi_Z m_0\|^2$ after dropping an additional nonpositive term. They are
$$
 S=q-L\rho\delta^2,\qquad
 B=q\lambda-L\rho\delta(\beta-\lambda),\qquad
 D_0=L\rho(\beta-\lambda)^2-q\lambda^2-\tfrac43\lambda(2-\lambda).
$$
Set $\lambda=L\rho\delta\beta/(q+L\rho\delta)$ so $B=0$. For $0<\lambda<1$ and $\delta>0$, $D_0\le0$ follows when
$$
 \delta\left(\frac43\frac{2-\lambda}{1-\lambda}-q\right)\ge q.
$$
The [checker](noise.py) chooses $\delta$ by bisection, rounds $S$ down, and verifies both coefficient conditions at each stage in rational arithmetic. The $\gamma$ values are fixed proof parameters specified in the code. Their scale comes from balancing $\gamma(r/d)\delta^2$ against $\beta^2 E_1^2/\gamma$.

Both schedules satisfy $1-\prod(1-\lambda)\le .28$ by direct calculation. Hence the [projection argument](cap.md#3-projecting-the-past-gradients) applies on the noisy path with no change. Sum the one-step inequalities and double for the clean objective. The resulting bound is
$$
 \boxed{\mathbb E[f(X)-f(u)]\le
 [2(1-S_0)+8\cdot10^{-13}]\|u\|^2
 +2\sum_j\beta_j^2(E_{2,j}+E_{1,j}^2/\gamma_j).}
$$
The [output](noise.log) rounds the total upward at $\|u\|=1$. Only the first term scales with the minimizer radius. This certificate does not exclude regressions when the start is near the optimum.
