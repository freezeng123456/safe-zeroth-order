# Two unequal confirmation radii handle unknown curvature

At 128 dimensions and 64 calls the [symmetric pair](band.md) can stall more than 99.9% of the time on a scalar quadratic of curvature 1. Moving the forward site farther from zero resolves this failure. A single pilot provides both the direction and an estimate of which side should be longer.

| Scored curvature width | Pilot radius $R$ | Worst expected final gap, two batches | Lower bound for any safe private fixed batch |
|---|---:|---:|---:|
| At most .06 | .80 | below .0063975 | above .006453 |
| At most .10 | .63 | below .00644625 | above .006453 |

The interval may lie **anywhere in $[1,4]$**. Each function can have a different interval. The second row includes the entire [previous band](band.md). [Rational checks](narrow_check.py) · [Log](narrow_check.log).

Use the same game with $\delta=.02/\sqrt{128}$, report zero at zero, arbitrary subsequent errors bounded by $\delta$ that may react to present and earlier sites and earlier reports, and the clean objective fixed before the private random draw. Require $f(X)\le f(0)$ on every run for the global $[1,4]$ class with unconstrained minimizer in the unit ball. Queries and output lie in that ball. Score the worst expected clean gap over errors and objectives with starting gap $\Delta\le D=.00648$ and curvature in some $[\lambda-\rho,\lambda+\rho]\subset[1,4]$ on the **radius-$R$ ball**. Here $2\rho$ is the width in the table. Curvature bounds mean strong convexity and gradient Lipschitz bounds, allowing nonquadratic functions. Outside that smaller ball only the global assumptions apply. The [fixed lower bound](finite_audit.md) carries over since both scoring classes contain the curvature-2.5 hard family. It needs safety even on stationary functions outside the scoring class.

## Policy

Use the same random regular simplex of 62 unit vertices $u_i$ in a Haar 61-plane with projector $P$ as in [the symmetric pilot](band.md). Query $R u_i$ and put
$$
 Z=-\frac{61}{62R}\sum_i y_i u_i,\quad v=Z/\|Z\|,\qquad
 z=\operatorname{clip}_{[1.1,3.9]}(2\bar y/R^2).
$$
Use any unit vector in the plane if $Z=0$. The raw mean $\bar y$ estimates curvature because the linear term cancels. Write
$$
 C(z)=\frac{(4-z)(z-1)}3,\qquad
 t=\sqrt{8\delta/C(z)},\qquad
 a=t(z-1)/3,\quad b=t(4-z)/3.
$$
Query $-av,bv$ together. Use
$$
 m=\left[\frac{y(-av)-y(bv)-2\delta-2a^2+b^2/2}{t}\right]_+,\qquad X=mv/4 .
$$
Here $a+b=t<.383<R$. Put $g=-\nabla f(0)$ and $q=g^\top v$. The global upper Taylor bound at $-av$ and lower bound at $bv$ give $m\le q_+$ regardless of the pilot. Thus $\|X\|\le1$ since $\|g\|\le4$. Whenever $m>0$, the clean decrease is at least $qm/4-m^2/8\ge m^2/8$. No knowledge of the interval is used for safety.

For a scalar quadratic with known curvature $\lambda$ the worst loss in this lower estimate of $q$, before taking the positive part, is
$$
 \frac{(4-\lambda)a^2+(\lambda-1)b^2+8\delta}{2(a+b)}.
$$
At a fixed total length the minimizing ratio is $a:b=(\lambda-1):(4-\lambda)$. Optimizing the total gives the rule above with $z=\lambda$ when the radii are feasible and $1<\lambda<4$. The shortened backward site on a flat function reduces the penalty $2a^2$. Clipping keeps both radii feasible near the endpoints.

## The curvature-one failure disappears

Take $f(x)=f(0)+\|x\|^2/2-\sqrt{2D}\,u^\top x$ for a fixed unit $u$. With exact pilots and adverse final errors, the [symmetric test](finite_audit.md#what-transfers-to-absolute-gap) moves with probability below .001. Under **every** allowable error sequence the asymmetric test moves with probability greater than $1-5\cdot10^{-13}$ and has expected final gap below .005814.

Indeed $4\delta/R^2<.1$ forces $z=1.1$ even allowing an unknown offset. The worst slope loss squared is $B^2=2\delta(.1)^2/C(1.1)$ by the preceding formula. The simplex estimate obeys $\|Z-Pg\|^2\le61\delta^2/R^2$ from its operator norm. For $p=\|Pu\|^2$, distance to the ray through $v$ gives
$$
 q_+^2\ge 2Dp-61\delta^2/R^2.
$$
Thus $p>.066$ implies $q>B$ for both radii. Since $p\sim\operatorname{Beta}(30.5,33.5)$,
$$
 \Pr(p\le.066)\le .066^{16}\mathbb E p^{-16}
 =.066^{16}\prod_{j=1}^{16}\frac{64-j}{30.5-j}<5\cdot10^{-13}.
$$
The gap claim follows from $\mathbb E p=61/128$ and the decrease bound below. This comparison isolates the confirmation step. It uses the same pilot rank and the same number of values.

## Error in the asymmetric certificate

The mean cancels the pilot's linear term exactly, so
$$
 |z-\lambda|\le\eta,\qquad
 \eta\ge\max\{.1-\rho,\rho+4\delta/R^2\}.
$$
The $4\delta/R^2$ covers both the unknown offset and the mean paid error. If the true center is outside the clipping interval, clipping to the nearer endpoint can introduce at most $.1-\rho$ extra absolute error relative to the true center, already covered by the maximum.

Use the scored lower Taylor bound at $-av$ and upper bound at $bv$. Then $m\ge(q-B)_+$ where
$$
 W(z)=1-2C(z)/3,\qquad
 J=\frac{(4-\lambda+\rho)a^2+(\lambda-1+\rho)b^2}{t^2}
   =C(\lambda)+(z-\lambda)^2/3+\rho W(z),\qquad
 B=t(C(z)+J)/2.
$$
On $q>B$ the decrease is at least $[q^2-(q-m)^2]/8\ge(q^2-B^2)/8$. Safety handles the other cases. Thus the decrease is always at least $(q_+^2-B^2)/8$. The loss from estimating curvature enters through the identity
$$
 B^2=8\delta\left[J+\frac{(J-C(z))^2}{4C(z)}\right],\qquad
 J-C(z)=(\lambda-z)(5-2z)/3+\rho W(z).
$$
On any interval of possible $z$ let $C_*$ be the minimum of $C$, $w=1-2C_*/3$ and $s=\max |5-2z|/3$. A deterministic bound, requiring no independence between the two pilot statistics, is
$$
 B^2\le8\delta[C(\lambda)+H],\qquad
 H=\eta^2/3+\rho w+(\eta s+\rho w)^2/(4C_*).
$$

## Combining the pilot and the pair

The minimizer lies within $\sqrt{2D}<R$ of zero by global strong convexity. Therefore $\|g\|^2\ge2(\lambda-\rho)\Delta$ follows from the local lower quadratic model along the segment to it. Distance to the nonnegative ray gives $q_+^2\ge\|Pg\|^2-\|Z-Pg\|^2$. Let $A$ bound $\mathbb E\|Z-Pg\|^2$. Since $\mathbb E P=(61/128)I$, the expected gap is bounded by
$$
 \Delta-\frac{2(61/128)(\lambda-\rho)\Delta-A-8\delta[C(\lambda)+H]}8 .
$$
It increases with $\Delta$, so evaluate it at $D$. Put $\alpha=2(61/128)D$.

**Width .06.** Use $\rho=.03,R=.80,\eta=.07$, with $C_*=C(1.1)$ and the looser bounds $s=w=1$. The [simplex estimate](band.md#why-the-pilot-works-over-the-entire-scored-class) gives
$$
 A=61(F_0+N)^2,\qquad F_0=\rho R/\sqrt{127},\quad N=\delta/R .
$$
Indeed the clean residual on the sphere after subtracting the linear term, constant and $\lambda$ quadratic and dividing by $R$ has Lipschitz constant $\rho R$. The population mean cancels, spherical Poincaré bounds the centered variance by $F_0^2$, and the scaled simplex matrix has squared operator norm $61/62$. The minimum of $\alpha(\lambda-\rho)-8\delta C(\lambda)$ occurs at $2.5-3\alpha/(16\delta)$. Subtracting $A+8\delta H$ leaves more than .00066, yielding the first row.

**Width .10.** Use $\rho=.05,R=.63,\eta=.068$. In the pilot bound one can retain the mixed term explicitly,
$$
 A=61(F_0^2+2\cdot .803F_0 N+N^2)<.001726 .
$$
The inequality for the first absolute moment used here is proved below. For each interval $[\ell,u]$ between successive cuts
$$
 1.05,\ 1.30,\ 1.50,\ 1.60,\ 1.70,\ 1.75,\ 1.80,\ 1.85,\ 2.50,\ 3.95
$$
bound $z$ by $[\ell-\eta,u+\eta]\cap[1.1,3.9]$ and evaluate $C_*,s,w$ at the endpoints as appropriate. Minimize the same quadratic in $\lambda$ exactly on each interval by clipping its vertex. The [rational verification](narrow_check.py) covers the entire intervals and leaves more than .00027 after subtracting $A+8\delta H$ everywhere. This gives the second row.

## A first absolute moment bound for the pilot

If $F$ is geodesically $L$-Lipschitz on the unit sphere in $\mathbb R^{128}$ and $U$ is uniform, then
$$
 \mathbb E|F(U)-\mathbb EF(U)|\le L\mathbb E|\arcsin U_1|
 < .803L/\sqrt{127}
$$
for $L>0$. To see this, let $T=\arcsin U_1$ and write the increasing quantile rearrangement $h(t)=Q_F(\Pr(T\le t))$ on $(-\pi/2,\pi/2)$, with $Q_F$ the lower quantile of $F(U)$. It has $h(T)$ distributed as $F(U)$. The sublevel set at $h(t)$ has at least the mass of the cap $\{T\le t\}$. Its geodesic $r$-neighborhood has at least the mass of $\{T\le t+r\}$ by [Lévy's spherical isoperimetric theorem, Theorem 14.1](https://sites.lsa.umich.edu/barvinok/wp-content/uploads/sites/1434/2025/05/total710.pdf#page=57). Lipschitz continuity gives $h(t+r)\le h(t)+Lr$. Hence $LT-h(T)$ is nondecreasing in $T$. With $I=\mathbf1_{\{h(T)>\mathbb E h(T)\}}$, nonnegative covariance of two nondecreasing functions gives
$$
 \mathbb E|h(T)-\mathbb Eh(T)|=2\operatorname{Cov}(I,h(T))
 \le2L\mathbb E[IT]\le L\mathbb E|T|.
$$
Finally $|\arcsin x|\le |x|/\sqrt{1-x^2}$. The density of $U_1$ is $\kappa(1-x^2)^{62.5}$ with $\kappa=4^{63}(63!)^2/(\pi\,126!)$. Integration bounds $\mathbb E|T|$ by $2\kappa/126$, giving the displayed constant. Apply this with $L=\rho R$ to each pilot residual before bounding the product with its own error by the absolute residual times $N$. No joint independence is required.
