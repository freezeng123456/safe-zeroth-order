# What one unknown curvature costs at half budget

Consider the noiseless game with $d$ even, $k=d/2$, one free reading $f(0)=0$, and $k$ paid adaptive values. All query sites and the answer lie in the unit ball. Consider the boundary spikes
$$
 f(x)=\tfrac12 x^\top[\beta I+(\lambda-\beta)uu^\top]x-\lambda u^\top x,
 \qquad \|u\|=1,\quad 1\le\lambda,\beta\le4.
$$
Here $u,\lambda,\beta$ are fixed before private randomization. In a Haar rank-$k$ span, the best action given all parameters is
$$
 X_* = \min\{\lambda/[\beta+(\lambda-\beta)p],\ 1/\sqrt p\}\, Pu,
 \qquad p=\|Pu\|^2 .
$$
Set the action to zero at $p=0$. The comparison below concerns matching each model's **own** expected span optimum. The [worst absolute gap over all quadratics](../bounds.md) is a different question.

## An adaptive lower bound with a matching leading term on the isotropic slice

Restrict to $\lambda=\beta$ unknown. Write $R$ for the infimum over policies of
$$
 \sup_{u,\lambda}\left\{\frac{2}{\lambda}\mathbb E[f(X)-f(u)]-(1-k/d)\right\}.
$$
The rank-$k$ oracle here has normalized loss $1-k/d$. At $d=128$,
$$
 .00177119 < R < .00194918 .
$$
At growing half budget $R=1/(4d)+O(d^{-2})$. A lost direction costs $1/d$ on this scale. In particular no adaptive policy matches the individual span optima throughout the spike family, even in the infimum. The lower bound applies with arbitrary measurable feedback and unrestricted output within the ball.

**Upper bound.** Query a Haar $k$-frame at radius $h$, and write $Y$ for the vector with components $-f(he_i)/h$. As $h\downarrow0$, $Y\to\lambda Pu$ in frame coordinates. Return $mY/\|Y\|$ in this frame, using zero if needed, where
$$
 m=\mathbb E\sqrt p=\frac{\Gamma((k+1)/2)\Gamma(d/2)}
 {\Gamma(k/2)\Gamma((d+1)/2)},\qquad
 p\sim\operatorname{Beta}(k/2,(d-k)/2).
$$
The excess tends to $k/d-m^2$ uniformly in the parameters since $Y/\lambda$ has a parameter-free law and the normalized losses are bounded. Stirling's expansion gives the stated asymptotic upper bound. For $128,64$ the ratio in $m$ reduces to a product of rationals.

**Lower bound.** Fix the private tape and average over $u$ uniform and $t=1/\lambda$ independent with density
$$
 \pi(t)=\frac2{Lt}\sin^2\!\left(\frac{\pi\log(4t)}L\right),
 \qquad 1/4\le t\le1,\qquad L=\log4 .
$$
Write $q_i$ for the coordinates of $u$ on sequential orthonormal innovations of the queries. Up to the first dependent query, each innovation is chosen using only the past. At the first dependent query and thereafter, complete the innovation basis by the next orthogonal query component if available, and otherwise by an arbitrary new orthogonal axis. Equivalently at dependence give the analyst all previous coordinates and $t$. For any fixed $t$ the coordinate vector $q$ has the first $k$ coordinates' law on a uniform sphere, since the residual direction remains conditionally uniform. The residual after the padded $k$ axes remains conditionally uniform as well. Hence the normalized average loss less $1-k/d$ is at least the mean squared error in $q$.

Let $D$ denote $k$ independent queries. On $D$, in these axes the sites form an invertible lower triangular matrix $A$. Put $b_i=\|x_i\|^2/2$, $W=A^{-1}b$, $V=A^{-1}y$ for replies $y$. Along a fixed record,
$$
 q=W-tV,\qquad
 \pi(t\mid y)\propto \pi(t)t^k(1-\|W-tV\|^2)_+^a,
 \qquad a=(d-k-2)/2 .
$$
Indeed the change of variables contributes $t^k/|\det A|$, by successive one-coordinate substitutions. Each site is already fixed given earlier replies, so no differentiability of the policy is needed. The event $D$ is known given the record.

For $d-k>4$, both density and first derivative vanish at posterior endpoints. Integration by parts and Cauchy–Schwarz give $\operatorname{Var}(t\mid y)\ge1/I(y)$, with $I$ the posterior mean of the negative second log derivative. In particular the conditional squared error in $q$ is at least $1/J(y)$, with $J=I/\|V\|^2$. A zero $V$ is null by the volume argument below. For $p=\|q\|^2$,
$$
 J(y)\le\mathbb E\left[
 \frac{k-t^2(\log\pi)''(t)}{\|W-q\|^2}
 +\frac{2a}{1-p}+\frac{4ap}{(1-p)^2}\ \Bigm|\ y\right].
$$
The numerator of the first fraction is positive. In fact with $z=\pi\log(4t)/L$, $b=\pi/L$ it is $k-1+2b^2\csc^2 z+2b\cot z$ with mean $k-1+4b^2$.

For each fixed $t$, $W_i$ depends only on earlier coordinates of $q$. Extend those predictable functions to all of $\mathbb R^k$ by arbitrary values after a dependent site or infeasible earlier coordinates. The triangular map $q\mapsto W-q$ preserves volume by successive translations and reflections. Thus the preimage of a radius-$r$ ball has exactly that ball's volume. As the density of $q$ is radially decreasing, the preimage has probability no larger than the centered ball. Integrating this inequality gives
$$
 \mathbb E[\mathbf1_D/\|W-q\|^2\mid t]\le \mathbb E[1/p]=(d-2)/(k-2).
$$
Consequently $\mathbb E[\mathbf1_D J]\le C$, where beta moments give
$$
 C=(k-1+4\pi^2/L^2)\frac{d-2}{k-2}
 +(d-2)+4a\frac{k(d-2)}{(d-k-2)(d-k-4)}.
$$
Cauchy–Schwarz lower-bounds the full-rank contribution by $\Pr(D)^2/C$.

On $D^c$ at least one of the padded axes was unqueried at the time it was added. To see the missing cost rigorously, **use a different completion on this branch**. Skip dependent sites and give the analyst $t$ and the true innovation coordinates as they arise. There are at most $k-1$ independent sites, so extend the resulting span to dimension $k-1$, then add an untouched last axis. The conditional mean squared error on this last axis is at least $(1-p_{k-1})/(d-k+1)$, with $p_{k-1}$ the first $k-1$ coordinates' squared norm. Using this convention also on $D$ leaves the same spherical coordinate law on the combined experiment. This is because the choice of the next independent axis or padding, including all intervening dependent replies, uses only $t$ and earlier coordinates.

Set $x=1-2(d-k+1)/C$, $s=(k-1)/d$. The two contributions sum to at least
$$
 \frac{1-2\Pr(p_{k-1}>x)}{C}
 \ge \frac{1-2\exp[-\frac d2(s\log(s/x)+(1-s)\log((1-s)/(1-x)))]}{C}
$$
when $x>s$, by the Chernoff bound for the ratio of independent chi squares. Indeed the deficient branch contributes at least $2(\Pr(D^c)-\Pr(p_{k-1}>x))/C$. At $d=128$, $1/C=.00177122977\ldots$ and the exponential is below $.00000901$. As $d$ grows, $C=4d+O(1)$ and the tail is exponentially small. Averaging the fixed-tape bound over the private tape proves the claim.

The normalization matters. At a model with curvature $\lambda$ the unnormalized excess is $\lambda/2$ times the normalized excess. The obstruction above gives an unnormalized spike-family excess of at least $.00088559$ somewhere at $d=128$. It does not describe which curvature is hardest.
