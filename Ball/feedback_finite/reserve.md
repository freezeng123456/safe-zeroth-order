# Protecting the final output without extra calls

Run either [noisy feedback schedule](noise.md) unchanged, including its design radii and radius cap. Accumulate
$$
 G^2=\sum_{j=1}^n\|\widehat g_j\|^2
$$
using the estimated steps **before** multiplying by $\beta_j$ or projecting. Return the final candidate if $G^2\ge g_*^2$. Otherwise return zero.

| Dimension | Paid calls | Design level $c_*$ | Threshold $g_*$ | Expected clean gap at most |
|---:|---:|---:|---:|---:|
| 2,048 | 1,024 | .00000112 | .012 | 1.029039849607 |
| 4,096 | 2,048 | .000059 | .115 | 1.028373481586 |

For every $0\le c\le c_*$ in the [fixed-objective, causal-error model](../README.md#1-exactly-what-the-algorithm-knows), the returned point $X$ satisfies **$f(X)\le f(0)$ on every run**. Individual probes and intermediate anchors can be worse than the start. The [alternative with shortened steps](safe.md) also protects each intermediate anchor at smaller noise levels.

The expected bounds agree with the original bounds after rounding up. At 2,048 this retains the strict separation from [every private fixed batch](angular.md). The [rational check](reserve.py) verifies the constants in both rows.

## Deterministic error budget

Write $z_0=0$, $v_j=\beta_j\widehat g_j$, $z_j=t_j(z_{j-1}+v_j)$ where $0<t_j\le1$ caps the norm at $R=.99$. Set $Q_j$ to the measured projector and $e_j=\widehat g_j+Q_j\nabla f(z_{j-1})/4$. In the notation of the [estimator](noise.md#1-sites-and-updates) put
$$
 E_j=\frac{K_j\sqrt{b_j}}4
 \left(\frac{3\eta_j}4+\frac{\kappa_j c_*}{\eta_j\sqrt d}\right),
 \qquad K_j=\|D_j\|_{\rm op}.
$$
Here $\kappa_1=2$ accounts for the possible initial offset and $\kappa_j=1$ thereafter because centering removes the anchor value. The Taylor remainder after subtracting $5\eta_j^2/4$ has magnitude at most $3\eta_j^2/4$. Thus $\|e_j\|\le E_j$ for every realization. Use the following bounds, with $1\le\beta_j\le1.22$ throughout.

| Dimension | $E\ge(\sum E_j^2)^{1/2}$ | $B\ge(\sum\beta_j^2 E_j^2)^{1/2}$ |
|---:|---:|---:|
| 2,048 | .0047 | .0055 |
| 4,096 | .047 | .054 |

## Why accepting is safe

When no projection clips, smoothness and $v_j\in\operatorname{range}(Q_j)$ give
$$
 f(z_n)-f(0)\le
 \sum_j \left[-\beta_j(4-2\beta_j)\|\widehat g_j\|^2
 +4\beta_j E_j\|\widehat g_j\|\right]
 \le -1.90G^2+4BG .
$$
Both rows satisfy $1.90g_*>4B$. This permits a small estimated step to consume some of the decrease supplied by the others.

If any projection clips, the orthogonal increments imply $\|z_n\|=R$. In one block abbreviate $z=z_{j-1}$, $v=v_j$, $t=t_j$. As in the [projection calculation](safe.md#descent-on-every-run), orthogonality implies $1-t\le t\|v\|^2/(2R^2)$ and $\|t(z+v)-z\|^2\le t\|v\|^2$. Also $\nabla f(z)^\top z\ge f(z)-f(0)\ge-2$. Applying smoothness yields
$$
 f(z_j)-f(z)\le t\left[-A\|v\|^2+4 E_j\|v\|\right],
 \qquad A=4/1.22-2-R^{-2}.
$$
Put $L^2=\sum_j t_j\|v_j\|^2$. This dominates the telescoping sum of the increases of $\|z_j\|^2$ since $t_j^2\le t_j$. Hence $L\ge R$ and
$$
 f(z_n)-f(0)\le -A L^2+4EL\le0
$$
by $AR>4E$. This proves safety in both cases.

## Why the fallback costs so little in the worst expected gap

When $f(0)-f(u)\le1$, safety gives an expected gap at most 1. In the other case put $a=-\nabla f(0)/4$. Strong convexity implies
$$
 4\|a\|>\frac{1}{\|u\|}+\frac{\|u\|}{2}\ge\frac32 .
$$
We will show that $G<g_*$ is then extremely unlikely. The projection of this **fixed** initial gradient onto all the measured directions is typically large. We must account for the change of gradient at later anchors.

Let $P=\sum Q_j$ and define
$$
 h_j=\frac{\nabla f(z_{j-1})-\nabla f(0)-(5/2)z_{j-1}}4 .
$$
Centering the curvature interval $[1,4]$ gives $\|h_j\|\le3\|z_{j-1}\|/8$. This follows, for example, by integrating the centered Hessian for smooth approximations and passing to the limit. Since $Q_j z_{j-1}=0$, we have $Q_j a=\widehat g_j-e_j+Q_j h_j$. Also $\|z_{j-1}\|\le1.22G$ by orthogonality and contraction at each update.

Use $\tau=1$ at 2,048 and $\tau=.28$ at 4,096. Outside the events $\|Q_j h_j\|^2>\tau\|h_j\|^2$ for $j\ge2$, the triangle inequality in the direct sum of the measured spaces gives
$$
 \|Pa\|\le G+E+\tfrac38(1.22)G\sqrt{(n-1)\tau}.
$$
Consequently $G<g_*$ would imply $\|Pa\|^2/\|a\|^2<x$, with $x=.01$ at 2,048 and $.38$ at 4,096.

For a Haar rank-$r$ projection in dimension $m$, the squared fraction of a fixed nonzero vector captured has law $\mathrm{Beta}(r/2,(m-r)/2)$. With $p=r/m$, its lower tail at $y<p$ or upper tail at $y>p$ is bounded by
$$
 \left[\left(\frac yp\right)^r
 \left(\frac{1-y}{1-p}\right)^{m-r}\right]^{1/2}.
$$
Indeed write the fraction as $U/(U+V)$ using independent chi-squares of $r$ and $m-r$ degrees of freedom. Apply the exponential moment bound to $(1-y)U-yV$ with parameter $(y-p)/(2y(1-y))$.

The cumulative $P$ is Haar of rank 1,020 or 2,042 since every new frame is fresh in the unused space. For the upper tails, condition on the past before each block. Then $h_j$ is fixed and only its component in the unused space can contribute. If that component vanishes the event is impossible. Otherwise the same bound applies in the current unused dimension $m$ with rank $r=b_j-1$. This conditioning permits arbitrary causal errors.

Each required tail is below $10^{-24}$ by [exact comparison after squaring](reserve.py). There is one lower tail in both designs and six additional upper tails at 4,096. Thus if the initial gap exceeds 1, the fallback probability is below $7\cdot10^{-24}$. Replacing the candidate by zero raises the clean gap by at most 2 on such a run. Adding this probability charge to the unrounded [original bound](noise.py) gives the displayed results.
