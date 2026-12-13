# A finite interval where a pure curvature call cannot pay

For the [same family](README.md) where a curvature reading eventually improves on every fixed design, the opposite ordering holds on a substantial finite interval. For **every even $128\le d\le480{,}000$**, a single fixed batch beats every adaptive method whose paid queries span at most $k-1$ directions, with $k=d/2$. This includes a final query taken entirely in the pilot span. The statement does not rule out using feedback while retaining rank $k$.

## Lower bound on all rank-losing methods

At the member $\lambda=\beta=L$ the objective is $L\|x-u\|^2/2-L/2$. Average over a uniform $u$ fixed before private draws. Each independent query gives at most one new orthogonal coordinate of $u$. Even if given that coordinate explicitly, conditional on the past the remaining component is uniform on the residual sphere. Skip dependent queries and pad the span to $k-1$ by independent innovations after the record. The posterior mean minimizes squared error. Its expected gap is $L(1-(k-1)/d)/2=L/4+L/(2d)$. Averaging over private tapes gives the same worst-case lower bound.

## Fixed construction

Probe $k$ perpendicular Haar axes at radius $d^{-4}$. Estimate $Z=\lambda Pu$ by the negative forward quotients and project their vector divided by $L$ onto the unit ball. First analyze exact $Z$, with $p=\|Pu\|^2$ and $K=\beta+(\lambda-\beta)p$.

Temporarily extend the middle quadratic formula to all arguments. Its constrained span optimum is $\lambda Pu/K$ for every $p$, since $K-\lambda\sqrt p=(1-\sqrt p)(\beta(1+\sqrt p)-\lambda\sqrt p)\ge0$. Clipping along this ray can only lower its loss. Thus the comparison quadratic's gap relative to the actual minimum is bounded above by
$$
 Q(p)-D+\frac{\lambda^2p(K-L)^2}{2KL^2}.
$$
The mean of the last term is at most
$$
 \frac{2.505^2(.005)^2}{4(2.495)L^2}<2.53\cdot10^{-6}.
$$
Using $Q(1/2)-D\le L/4$, $|Q''|=|\lambda^2\beta(\lambda-\beta)/K^3|<.011$ and $\operatorname{Var}p=1/(2(d+2))$, the first two terms have mean at most $L/4+.00275/d$.

At the actual clipped point $s=u^\top x=\min(\lambda p/L,\sqrt p)$, the first switch contributes at most $.005(.35)^2$ and the second at most $.005/4+2(.005)^4$. The two departures from the comparison quadratic occur on disjoint events, both contained in $|p-1/2|\ge.148$. Chebyshev therefore bounds their total mean by $.001251/[2(.148)^2 d]<.02856/d$.

Finally, replacing $Z$ by the measured quotients changes the answer by at most $.501\sqrt{k}\,d^{-4}$ since the initial curvature is $\beta$. The gradient norm on the ball is at most 8, so this adds less than $.00002/d$ for $d\ge128$. The full bound is
$$
 R_{\rm plain}\le L/4+2.53\cdot10^{-6}+.03133/d
 < L/4+1.25/d
$$
through the stated endpoint. At 128 this is below .625248 compared with the rank-losing lower bound .634765625. The large endpoint reflects the narrow curvature uncertainty built into the test. The proof gives a sufficient interval and no exact crossover location. The asymptotic and finite arguments together establish that the ordering really does change for this same family.
