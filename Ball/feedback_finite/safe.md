# Five batches that never worsen the current point

At $d=2048$, **1,024 paid values suffice to beat every private fixed batch while protecting the start on every run**. Fix any 1-strongly convex, 4-smooth $f$ on $\mathbb R^d$ with minimizer $u$ in the unit ball before private draws. Each error may react to past replies and the current site, with magnitude at most $c/\sqrt d$. The free reading $Y_0=0$ at zero implies only $|f(0)|\le c/\sqrt d$.

| Design valid for | Worst expected clean gap | Proof parameter $\gamma$ |
|---|---:|---:|
| $0\le c\le c_*=10^{-10}$ | $<1.0289$ | .0005 |
| $0\le c\le c_*=10^{-8}$ | $<1.0291$ | .005 |

The [fixed-batch lower bound](angular.md) exceeds **1.02912** even with exact readings and unrestricted postprocessing. Hence the comparison is strict throughout each interval. The [rational checker](safe.py) verifies both sides. The safety guarantee covers the updated anchors and final output. Probe values may be worse.

## Rule

Start at $z=0$ with unused space $Z=\mathbb R^d$. Both designs use the same steps.

| Block | Calls $b$ | Rank | Multiplier $\beta$ |
|---:|---:|---:|---:|
| 1 | 205 | 205 | 1.217990006431073 |
| 2 | 205 | 204 | 1.189784801122367 |
| 3 | 205 | 204 | 1.155908642174676 |
| 4 | 205 | 204 | 1.114608283676864 |
| 5 | 204 | 203 | 1.063613033811439 |

In a block of size $b$ draw a fresh Haar orthonormal frame $A=(a_i)_{i=1}^b$ in $Z$. Initially set $C=I,\ \kappa=2$ and subsequently $C=I-\mathbf1\mathbf1^\top/b,\ \kappa=1$. Put
$$
 Q=ACA^\top,\qquad \eta^2=4\kappa c_*/135,\qquad E=3\sqrt b\,\eta/8.
$$
Read $Y_i$ at $z+\eta a_i$. Shorten the estimated movement by its error bound, stopping at zero,
$$
 \widehat g=-AC(Y-\tfrac54\eta^2\mathbf1)/(4\eta),\qquad
 h=(1-E/\|\widehat g\|)_+\widehat g,\qquad h=0\ \text{if }\widehat g=0.
$$
Update $z\gets\Pi_R(z+\beta h)$ by radial projection to radius $R=.99$ and $Z\gets Z\cap\ker Q$. Return the last $z$. All queries are legal since $z\perp Z$ and $R^2+\eta^2\le1$. Centering costs four directions, leaving rank 1,020. No anchor check is charged or needed.

## Descent on every run

Let $g=-Q\nabla f(z)/4$. Each Taylor remainder lies in $[\eta^2/2,2\eta^2]$. After subtracting $5\eta^2/4$, the absolute residual is at most $3\eta^2/4$. The first block must also absorb the initial error. Later centering removes the unknown anchor value. Since $\sqrt d>45$ and $\kappa c_*/45=3\eta^2/4$,
$$
 \|\widehat g-g\|\le\frac{\sqrt b}{4\eta}
 (3\eta^2/4+\kappa c_*/45)=E.
$$
Thus $g^\top h\ge\|h\|^2$ and $\|h-g\|\le2E$. Write $v=\beta h$ and $z'=t(z+v)$ for the projected point. Orthogonality gives
$$
 1-t\le t\|v\|^2/(2R^2),\qquad
 \|z'-z\|^2\le t\|v\|^2.
$$
Indeed on clipping, $\|z+v\|-R\le\|v\|^2/(2R)$ and $t\|z+v\|^2\ge\|z\|^2$. Convexity and smoothness give $\nabla f(z)^\top z\ge f(z)-f(0)\ge-2$. Since $\nabla f(z)^\top v\le-4\|v\|^2/\beta$, smoothness yields
$$
 f(z')-f(z)\le t(2+R^{-2}-4/\beta)\|v\|^2\le0.
$$
In particular the algorithm stays at an optimal start for every allowed error sequence.

## Expected gap

Use the [interpolation inequality](../extrapolate.md#2-the-interpolation-inequality-can-be-reused) with the [one-step error bound](noise.md#3-charge-the-errors-at-the-same-anchor). Here $e=h-g$ lies in the measured span and
$\|e\|^2\le H=4E^2=\kappa b c_*/60$. Conditional on the past, $Q$ is Haar of rank fraction $\rho=\operatorname{rank}(Q)/\dim Z$. For any past-measurable vector $p$ the squared proposal term satisfies
$$
 \mathbb E\|Qp+\beta e\|^2
 \le(1+\gamma)\rho\|\Pi_Zp\|^2+(1+1/\gamma)\beta^2H.
$$
This is Young's inequality and requires no independence of $e$ and $Q$.

To see where this enters, the half-gap potential is $K+\|z\|^2-2w^\top z-S\|\Pi_Zw\|^2$, initially with $K=\|u\|^2,w=u$. Put $m=w-z+\nabla f(z)/4$. Interpolation updates $w'=w-\lambda m$ and $K'=K-2\lambda m^\top z-\frac43\lambda(2-\lambda)\|m\|^2$. Before projection the proposal contributes
$$
 \|Qp+\beta e\|^2-\|Qw'\|^2,\qquad p=\beta(w-m)-w',
$$
since $g=Q(w-m)$. The remaining unused-space term averages to $-(1-\rho)S_+\|\Pi_Zw'\|^2$.

Work backward from $S_+=0$. In each block put $L=1+\gamma$, $\delta=\beta-1$ and
$$
 q=\rho+(1-\rho)S_+,\qquad
 \lambda=\frac{L\rho\delta\beta}{q+L\rho\delta},\qquad S=q-L\rho\delta^2.
$$
Use $S$ as the next suffix value. The cross coefficient vanishes by construction. The checker verifies $L\rho(\beta-\lambda)^2-q\lambda^2-\frac43\lambda(2-\lambda)\le0$ in each block and $1-\prod(1-\lambda)<.28$. Thus the [projection charge](cap.md) applies at the actual anchors. With $S_0$ the initial guarantee, summing in objective units gives
$$
 \mathbb E[f(z_{\rm final})-f(u)]
 \le [2(1-S_0)+8\cdot10^{-13}]\|u\|^2
 +2(1+1/\gamma)\sum_j\beta_j^2 H_j .
$$
Run **python3 safe.py** with assertions enabled. The table uses $\|u\|\le1$. Pathwise descent also bounds every realized gap by $f(0)-f(u)\le2\|u\|^2$.
