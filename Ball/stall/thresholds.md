# How large a gap can still be invisible to a safe optimizer?

Let $0<\delta\le1/8$. Work in any dimension with the original unit ball, an initial report of zero at zero, and absolute error $\delta$ per reading. Every output must be no worse than zero for every admissible objective and error sequence. Let $\Delta=f(0)-\min f$. Ask when the optimizer can guarantee **positive expected decrease** for every function above a specified gap, using private randomness. The answer is sharp.

| Paid readings available | Threshold for positive expected decrease |
|---|---:|
| One | $23\delta/8$ |
| Two or more | $2\delta$ |

At equality, an adversary can force no movement. Above the threshold the proposed rules are safe on every run and have strictly positive gain in expectation. A fixed positive gap margin gives a uniform positive gain at fixed dimension. It can be extremely small in high dimension. Both upper designs are single batches. A free report zero matters because the clean starting value is unknown.

## One reading

Draw $x$ uniformly in the unit ball. For $r=\|x\|>0$ and $v=x/r$, project zero onto the interval
$$
 \left[(y(x)-2\delta-2r^2)/r,\quad (y(x)+2\delta-r^2/2)/r\right]
$$
and call the answer $p$. Return $-pv/4$. Return zero when $r=0$. The interval contains $\nabla f(0)^\top v$. Thus $|p|\le4$, and smoothness guarantees a decrease of at least $p^2/8$.

Write $F(x)=f(x)-f(0)$ and put
$$
 A=\max_{\|x\|\le1}\{F(x)-2\|x\|^2\},\qquad
 B=\max_{\|x\|\le1}\{\|x\|^2/2-F(x)\}.
$$
If no open set forces movement regardless of errors, continuity gives $A+f(0)\le3\delta$ and $B-f(0)\le3\delta$. Thus $A+B\le6\delta$, $B\le4\delta$.

Let the minimizer be $rv$, $v$ unit and $r>0$, and let $g=-\nabla f(0)^\top v$. We have $r\le g\le4r$. If $r\ge3/4$ then $B\ge r^2>4\delta$. Otherwise evaluating the two maxima at $-gv/3$ and $4rv/3$ by strong convexity at zero and smoothness at the optimum gives
$$
 A\ge g^2/6,\qquad B\ge\Delta+2r^2/3.
$$
Integrating the bound $-F'(s)\le\min(g-s,4(r-s))$ on this ray gives $\Delta\le P(t)r^2/6$, where $t=g/r$ and $P(t)=-t^2+8t-4$. Substitute the resulting lower bound on $r^2$ into the last display to get
$$
 \Delta/\delta\le\min\left\{\frac{6P(t)}{8t},\frac{4P(t)}{P(t)+4}\right\}.
$$
The second term increases up to $t=4$. The first decreases for $t\ge2$. They agree at $8/3$ with value $23/8$, proving sufficiency.

**Tight witness.** On a line take $r^2=27\delta/16$, $g=8r/3$, $f(0)=\delta$, $f'(0)=-g$ and curvature 1 to the left of $4r/9$, 4 to its right. In transverse directions add $\|x_\perp\|^2/2$. The minimizer is at $r$ on the line, with gap $23\delta/8$. Directly, $A=2\delta$ and $B=4\delta$. Indeed the maximizing axial locations are $-g/3$ and $4r/3$. The oracle clips each true value to
$$ [\|x\|^2/2-2\delta,\quad 2\|x\|^2+2\delta]. $$
This costs at most $\delta$. Any individual clipped reading is compatible with a quadratic minimized at zero, since its offset can vary in $[-\delta,\delta]$ and its scalar Hessian in $[1,4]$. Thus the one-call rule cannot safely move. Even almost-sure safety suffices here. A countable dense collection of convex mixtures of the two endpoint quadratics, including the endpoints, covers every clipped reading within tolerance. For each one, clip the same reply function to that quadratic's permitted interval. If the original policy moved with positive probability, one fixed stationary quadratic and one such error function would reproduce the movement on a positive-probability set, a contradiction. This avoids selecting the clean objective after seeing private randomness.

## Two readings

Draw a uniform unit vector $v$ and independently choose $b$ uniformly in $\{2,3\}$. With $h=\sqrt{2\delta/3}$, query $-hv,bhv$. Set
$$
 m=\frac{\big[y(-hv)-y(bhv)-2\delta-2h^2+b^2h^2/2\big]_+}{(1+b)h}.
$$
Return $mv/4$. When positive, $m$ lower-bounds $-\nabla f(0)^\top v$ and is at most 4. The decrease is at least $m^2/8$. If $\Delta>2\delta$, at $v$ in the direction of the minimizer at least one of these pairs has a strictly positive numerator even with the worst errors, by the [three-site inequalities](../simplex/stall_audit.md). The same holds on an open neighborhood by continuity. In dimension one the correct sign has positive probability. A uniform bound away from the threshold follows directly from the margin in those inequalities and $\|\nabla f\|\le8$ throughout the ball. The same compactness argument applies to the one-reading result, since the normalized functions form an equicontinuous compact family on the unit ball with bounded gradient and equi-Lipschitz gradients.

The [two indistinguishable functions](../simplex/stall_audit.md#indistinguishability-at-equality) at gap $2\delta$ on one line extend by adding the same transverse quadratic to each. Their midpoint replies agree everywhere and the second function has its minimum at zero. This rules out positive guaranteed progress at equality even with arbitrarily many calls.

## Conditional probability versus expectation

When the minimizer direction is known, three fixed sites guarantee at least $(\Delta-2\delta)_+/4$ decrease. With only two, the exact best worst-case probability of any strict decrease for $\Delta>2\delta$ is **one half**, even with adaptive sites. See [the two-call proof](../simplex/two_stop.md) and [the fixed-error extension](../simplex/stall_audit.md). A lower bound on success probability is quite different from a useful contraction in many dimensions.

For $d=128,c=.02$ one has $2\delta=.0035355\ldots$. A minimizer radius .02 implies gap at most .0008. The threshold alone would not establish a necessity to stall on a particular function. In the [paired calibration study](../feedback_finite/price/line/README.md), explicit stationary quadratics also fit [every individual noisy near-start record](../feedback_finite/price/line/near_fit/verify.log).
