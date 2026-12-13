# Four safe batches at 1,536 dimensions

At $d=1536$ with 768 paid values, **four adaptive batches beat every private fixed batch in worst expected clean gap**. Each accepted anchor is at least as good as its predecessor on every run. Queries themselves can have higher values.

| Design | Allowed noise scale $c$ | Worst expected gap |
|---|---:|---:|
| Any private fixed batch, arbitrary output rule | All, including zero | $>1.02991$ |
| Four safe batches with $c_*=10^{-12}$ | $0\le c\le10^{-12}$ | $<1.029794$ |
| Four safe batches with $c_*=10^{-9}$ | $0\le c\le10^{-9}$ | $<1.029864$ |

The [lower bound](truncated.md) uses exact reports. The [checker](four.py) recomputes both sides with rational arithmetic. Both upper bounds use strictly positive probe radii, even for exact data.

## Game and rule

Nature fixes a 1-strongly convex, 4-smooth function $f$ on $\mathbb R^d$ with minimizer $u$ in the unit ball before any private random draws. The free report zero at zero implies $|f(0)|\le c/\sqrt d$. The oracle may choose an additive error of magnitude at most $c/\sqrt d$ after seeing the current site and prior history. The sites of each batch are chosen before its replies. All paid sites and the output must lie in the unit ball. The risk is the supremum over these functions and error policies of the expected clean gap to $f(u)$.

Use [the safe update](safe.md) with $b=192$ calls in every batch. Start at $z=0$ with unused space $Z=\mathbb R^d$. The [backward recursion](../extrapolate_check.py) gives the following steps, rounded on its $10^{-15}$ grid.

| Batch | Dimension of $Z$ | Measured rank | Multiplier $\beta$ |
|---:|---:|---:|---:|
| 1 | 1536 | 192 | 1.216644508995314 |
| 2 | 1344 | 191 | 1.180690595648017 |
| 3 | 1153 | 191 | 1.135376729080111 |
| 4 | 962 | 191 | 1.076975732541028 |

Draw a fresh Haar orthonormal frame $A=(a_i)_{i=1}^b$ in $Z$. Use $(C,\kappa)=(I,2)$ initially and $(I-\mathbf1\mathbf1^\top/b,1)$ later. Set
$$
 Q=ACA^\top,\qquad \eta^2=4\kappa c_*/117,\qquad E=3\sqrt b\,\eta/8.
$$
Collect $Y_i$ at $z+\eta a_i$. Use
$$
 \widehat g=-AC(Y-\tfrac54\eta^2\mathbf1)/(4\eta),\quad
 h=\left(1-E/\|\widehat g\|\right)_+\widehat g,\quad
 z\gets\Pi_R(z+\beta h),\quad Z\gets Z\cap\ker Q,
$$
where $h=0$ at $\widehat g=0$ and $\Pi_R$ projects onto the radius-$R=.99$ ball. Return the fourth anchor. Centering eliminates each later anchor value at the cost of one direction. Thus 768 paid calls yield cumulative rank 765, with no checks at the anchors. Since $z\perp Z$, the squared site norms are at most $R^2+\eta^2<1$.

## Proof

Put $g=-Q\nabla f(z)/4$. The Taylor remainder per site lies in $[\eta^2/2,2\eta^2]$, giving absolute bias at most $3\eta^2/4$ after subtraction. The first batch also absorbs the initial error. Since $39<\sqrt{1536}$,
$$
 \|\widehat g-g\|
 \le\frac{\sqrt b}{4\eta}\left(\frac34\eta^2+\frac{\kappa c_*}{39}\right)
 = E .
$$
Shortening gives $g^\top h\ge\|h\|^2$ and $\|h-g\|^2\le4E^2=\kappa b c_*/52=:H$. For the proposal $v=\beta h$ write $z'=t(z+v)=\Pi_R(z+v)$. Orthogonality gives $1-t\le t\|v\|^2/(2R^2)$ and $\|z'-z\|^2\le t\|v\|^2$. Convexity gives $\nabla f(z)^\top z\ge f(z)-f(0)\ge-2$. Smoothness therefore implies
$$
 f(z')-f(z)\le t(2+R^{-2}-4/\beta)\|v\|^2\le0.
$$

For the expectation use the [interpolation argument](../extrapolate.md#2-the-interpolation-inequality-can-be-reused) with the [perturbed proposal](safe.md#expected-gap). For clarity, at the current anchor its half-gap potential is
$$
 K+\|z\|^2-2w^\top z-S\|\Pi_Z w\|^2,\qquad K_0=\|u\|^2,\quad w_0=u.
$$
Write $m=w-z+\nabla f(z)/4$. The tangent inequality updates $w'=w-\lambda m$ and $K'=K-2\lambda m^\top z-\tfrac43\lambda(2-\lambda)\|m\|^2$. Before clipping, the change of potential excluding the old $S$ term is
$$
 \|Qp+\beta(h-g)\|^2-\|Qw'\|^2-S_+\|(\Pi_Z-Q)w'\|^2
 -\tfrac43\lambda(2-\lambda)\|m\|^2,\qquad
 p=\beta(w-m)-w'.
$$
Conditionally on the past, $\mathbb EQ=\rho\Pi_Z$ for $\rho=\operatorname{rank}(Q)/\dim Z$. Young's inequality bounds the first term in expectation by
$(1+\gamma)\rho\|\Pi_Zp\|^2+(1+1/\gamma)\beta^2H$ even for errors responding to the sites.

Work backward from $S_+=0$. Take $\gamma=.00005$ for $c_*=10^{-12}$ and $.0015$ for $c_*=10^{-9}$. With $L=1+\gamma$ and $\delta=\beta-1$, put
$$
 q=\rho+(1-\rho)S_+,\quad
 \lambda=\frac{L\rho\delta\beta}{q+L\rho\delta},\quad
 S=q-L\rho\delta^2 .
$$
The cross term vanishes. The checker confirms
$L\rho(\beta-\lambda)^2-q\lambda^2-\tfrac43\lambda(2-\lambda)\le0$
in all four batches and $1-\prod_j(1-\lambda_j)<.28$. Thus the [projection surcharge](cap.md) applies at the actual anchors. Summing in objective units gives
$$
 \mathbb E[f(z_{\rm final})-f(u)]
 \le [2(1-S_0)+8\cdot10^{-13}]\|u\|^2
 +2(1+1/\gamma)\sum_j\beta_j^2H_j .
$$
The table uses $\|u\|\le1$. Separately, every realized gap is at most $f(0)-f(u)\le2\|u\|^2$.

## Reproduction and limitation

Run **python3 four.py** with assertions enabled for the arithmetic checks. Add **--trajectories** with NumPy for the [full-size tests](four.log). The wrapper uses the same callback and result conventions as [solver.py](solver.py).

    from four import solve_four
    result = solve_four(read, c_star=1e-9)
    x = result.x

Use a private seed for replay only. The theorem assumes ideal randomness and real arithmetic. Floating-point errors are outside the oracle bound.

The paired exact and noisy squared-hinge runs both improved the initial gap 1.59173 to about .7278. Shrinkage kept the optimal start fixed under adverse errors. **It also stalled at a nonoptimal start** with $\|u\|=.0001$, retaining the initial gap $1.62405\cdot10^{-8}$ through all four updates. These runs check implementation and illustrate the cost of protecting each step. They do not estimate minimax risk or establish a pointwise ordering.
