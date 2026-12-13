# A 64-call advantage with useful movement probability

At 128 dimensions, 64 paid values and $c=.02$, a second batch yields a finite gain across **every quadratic spectrum** and transfers to nonlinear objectives. The key change from the [rare-event result](all_quad.md) is the starting gap ceiling, here $D=.02592$, four times the earlier one. This level was included in the [earlier frozen study](transfer/protocol.md).

| Scored objectives | Pilot radius | Guaranteed reduction in worst gap relative to $D$, two batches | Upper bound for every fixed design |
|---|---:|---:|---:|
| All quadratics | 1 | > 1.72% | < .391% |
| All quadratics | .34 | > 1.29% | < .391% |
| Local odd residual $L\le .25$ | .43 | > 1.00% | < .391% |
| Local odd residual $L\le .5$ | .34 | > .54% | < .391% |

On quadratics with initial gap **equal** to $D$, radius one guarantees strict progress with probability above **73.78%**, progress over 1% with probability above 55.94%, and over 3% with probability above 22.42%. For each private fixed batch some quadratic and fixed field force probability of any movement below .391%. These bounds quantify different worst cases and are uniform over permitted reactive errors on the adaptive side.

[Algorithm](window.py) · [Rational check](window_check.py) · [Log](window_check.log) · [Companion bounds at 192–256](practical.md) · [New evaluation protocol](spectrum/protocol.md).

## Game

The objective is 1-strongly convex and 4-smooth on all of Euclidean space. Its global minimizer, all sites and the final point lie in the closed unit ball. The objective is fixed before drawing the private tape. There is a free report zero at zero with unknown true offset. All errors including the initial one are bounded by $\delta=.02/\sqrt{128}$ and may depend on the present query and history. A fixed batch chooses all paid sites before seeing any paid value.

Require nonincrease on **all** these instances, including stationary starts. Score the supremum $W$ of expected final clean gap over functions in the indicated row with $\Delta=f(0)-\min f\le D$ and all error laws. The reduction column means $(D-W)/D$. It does not promise that fraction on every smaller gap. The local condition at radius $R$ is
$$
 \left\|(\nabla f(x)+\nabla f(-x))/2-\nabla f(0)\right\|\le L\|x\|^2/2
 \quad (\|x\|\le R).
$$
An $L$-Lipschitz Hessian there suffices. An arbitrary even nonlinear component is allowed at $L=0$.

## Two batches

Choose 31 Haar orthonormal axes $w_i$ and spend 62 values estimating
$$
 Z=\sum_i w_i\frac{y(-Rw_i)-y(Rw_i)}{2R},\qquad v=Z/\|Z\|.
$$
Use $w_1$ if $Z=0$. Put $h=\sqrt{8\delta/3}$, $B_0=\sqrt{6\delta}$. The two late values at $\pm hv$ give
$$
 m=\left(\frac{y(-hv)-y(hv)}{2h}-\delta/h-3h/4\right)_+,\qquad
 \ell_0=\min\{m/2,B_0/4\}.
$$
The basic rule returns $\ell_0 v$. The implementation uses the longer of $\ell_0$ and
$$
 \min\{m/2,(m+(B_0/2-h^2/12)_+)/4\},
$$
clipped to unit length. This permits a larger step for strong signals. Both lengths retain the guarantees below. Neither version takes the true gap or the spectrum as input.

Put $g=-\nabla f(0)$, $q=g^\top v$. The full-class Taylor bounds imply $q\ge m$ when $m>0$, so $\ell\le m/2$ implies nonincrease. Under the local condition the central slope differs from $q$ by at most $\delta/h+Lh^2/6$. Thus
$$
 (q-B)_+\le m,\qquad B=B_0+Lh^2/6,\qquad
 m\le(q-B_0/2+Lh^2/6)_+ .
$$
For $q\ge B$ and $L\le.5$ both lengths are at most $q/4$, so the smooth decrease bound $\ell(q-2\ell)$ is nondecreasing up to the chosen step. For $q\in[B,B+B_0/2]$ using length $(q-B)/2$ gives at least $(q^2-B^2)/5$. Above that interval length $B_0/4$ gives at least $B_0^2/4$. Together with safety, writing $C=5B_0^2/4$,
$$
 f(0)-f(X)\ge\frac15\min\{(q_+^2-B^2)_+,C\}.
$$

## Charge pilot errors only where a move is possible in the lower bound

Let $P$ be the pilot projector. Write $p=\|Pg\|^2/\|g\|^2$ using any fixed unit direction at zero. Its distribution is $\operatorname{Beta}(15.5,48.5)$. Distance to the ray through $v$ gives
$$
 q_+^2\ge 2\Delta p-\|Z-Pg\|^2 .
$$
Define $\psi(z)=\min\{(z-B^2)_+,C\}$ and $J=\{2Dp>B^2\}$. The penalty from replacing $2\Delta p$ by the lower estimate can be bounded by $\mathbf1_J\|Z-Pg\|^2$, since $\psi$ is 1-Lipschitz and zero for $z\le B^2$. The [pilot variance calculation](practical.md#finite-projection-and-noise-bounds) for the odd clean residual plus the deterministic error bound gives
$$
 \mathbb E[\mathbf1_J\|Z-Pg\|^2]
 \le A=31\left(\frac{\delta}{R}\sqrt{\Pr(J)}
      +\frac{L R^2}{2\sqrt{127}}\right)^2 .
$$
This uses no independence of the errors and $J$. The conditional factor applies to the error term by its pathwise norm bound. For the nonlinear term keep the unconditioned second moment.

As $\Delta-\mathbb E\psi(2\Delta p)/5$ increases with $\Delta$,
$$
 \frac{D-W}{D}\ge\frac{\mathbb E\psi(2Dp)-A}{5D}.
$$
For $L=0$ the pilot error is bounded by $31\delta^2/R^2$ in squared norm on every run. At $\Delta=D$ a sufficient condition for more than fraction $s$ progress, $0\le s<B_0^2/(4D)$, is $p>(6\delta+5sD+31\delta^2/R^2)/(2D)$. The [checker](window_check.py) uses 10,000 intervals and lower bounds the unimodal density on each by the smaller endpoint value. It uses lower sums for the positive part and the lower tail to bound $\Pr(J)$ from above.

## A stationary function matching most directions

The [earlier dual construction](cone.md) used only a single perspective penalty. Here the positive part of a shifted perspective allows both signs of the axis to have a small exceptional cap. This keeps the approximation tight at a larger starting gap.

Use scaled coordinates $x_{\rm physical}=\sqrt{2D}\,x$ and divide all values by $2D$, preserving curvature. Write $x=tu+s$ with $s\perp u$ for a unit axis $u$. Set $a=1.86$, $Q=.88$, $p_0=.12$, $l^2=p_0/(1-p_0)$, $C_1=(3-a)/(6a)$, $\alpha=C_1 Q^2$. Take
$$
 f(x)=\tfrac12\|x\|^2+\tfrac a2\|s\|^2-t,\qquad
 F(x)=\tfrac12\|x\|^2+K^*(x)
$$
with the following extended-valued convex function on dual points $w-zu$, $w\perp u$:
$$
 K(w-zu)=\frac{\|w\|^2+z^2}{6}
         +\left(C_1\frac{\|w\|^2}{z}-\alpha z\right)_+,\qquad 0\le z\le1 .
$$
At $z=0$ allow only $w=0$, with penalty zero. Use infinity outside the domain. The perspective $\|w\|^2/z$ is closed convex with this convention. $K$ is $1/3$-strongly convex and minimized at zero, so its conjugate has 3-Lipschitz gradient and is stationary at zero. Both objectives therefore satisfy the full smooth class. The scored $f$ has spectrum 1 on $u$ and 2.86 elsewhere, gap $1/2$, and minimizer $u$ in scaled units.

On $|t|\le l\|s\|$ put $r=\|s\|$. We prove $-A_1\le F-f\le B_1$ for
$$
 A_1=1/6-\alpha,\quad d_0=l^2/(2a),\quad T=l^2/(4a^2C_1),\qquad
 B_1=d_0+\frac{(T+\alpha-2d_0)^2}{4(T-d_0+1/6)} .
$$

**Lower estimate.** In the conjugate take $w=as$ and $z=\min(1,ar/Q)$. For $z=1$ this gives at least $-A_1$ for $F-f$. For $z<1$ it gives at least $-A_1 z^2-(lQ/a)z(1-z)\ge-A_1$ since $lQ/a<2A_1$.

**Upper estimate.** For $z>0$ write $\|w\|=z q$. Use $t\le lr$ and maximize the resulting bound over $r\ge0$. Then $F-f$ is at most the supremum of
$$
 \frac{(zq+(1-z)l)^2}{2a}
 -\frac{z^2(q^2+1)}6-z(C_1q^2-\alpha)_+ .
$$
Include $d_0$ for $z=0$. For $q\le Q$ the expression is nondecreasing in $q$. For $q\ge Q$ it attains its maximum at $q=3l/(3-a)>Q$ for $0<z<1$ and is constant there in $q$ at $z=1$. Substitution gives
$$
 d_0+(T+\alpha-2d_0)z-(T-d_0+1/6)z^2\le B_1 .
$$

Return to original units and shift the stationary function by $D(A_1-B_1)$. The shift has magnitude below $\delta$, and now the difference is at most $D(A_1+B_1)<2\delta$ in absolute value off the two exceptional caps. Keep the clean starting value of the scored objective at zero. Give both objectives report zero at zero, their midpoint field elsewhere off the caps, and their respective clean values on the caps.

Safety even in expectation on the stationary instance forces zero output almost surely. Coupling the tapes gives zero on the scored objective whenever all paid sites miss the caps, up to a null set. For a private fixed design the locations are independent of a uniform hidden $u$. Each nonzero site has probability $\Pr(|U_1|>\sqrt{.12})$ of entering a cap for a uniform unit vector $U$. A union bound over 64 paid sites, by the same coordinate density estimate as [before](cone.md#averaging), gives less than .00391. Averaging selects a **fixed** axis before the private draw. Its expected final gap is greater than $(1-.00391)D$ since all gaps are nonnegative.

The fixed obstruction uses different stationary and scored offsets. If the true starting value is known exactly even for safety, this comparison would need another proof. The entire argument concerns protection at the initial point, with no claim of separation in the unrestricted game at 128.
