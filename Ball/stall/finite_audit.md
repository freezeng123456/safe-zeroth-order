# Independent check at 128 dimensions and 64 paid values

**Verdict.** The separation holds with safety on the full class and scoring restricted to
$$
 f(x)=q(x)-g u^\top x+f(0),\quad q(x)=5\|x\|^2/4,\quad
 g=.18,\quad \|u\|=1,\quad |f(0)|\le\delta=.02/\sqrt{128}.
$$
Every such objective has starting gap $\Delta=g^2/5=.00648$. The fixed-batch construction needs strict slack to justify the countable approximation below for expected safety. The original weights suffice for pathwise safety.

## Arbitrary private fixed batch

Use true offset zero and the fixed field $y(x)=q(x)+b(x)$, where $b(x)=\operatorname{sign}(-g u^\top x)(|g u^\top x|-\delta)_+$. Fix sites $x_0=0,x_1,\ldots,x_{64}$. Suppose the absolute slopes of $-g u^\top x$ on distinct-site chords are bounded by $L<\sqrt{3\delta}$. Write $M=3/2$ and choose
$$
 0<\sigma<\min\{\delta,2\delta-L^2/M\},\qquad
 w_0=0,\quad w_i=b(x_i)+\delta-\sigma\quad(i>0).
$$
Set $G(z)=\min_i(w_i+M\|z-x_i\|^2/4)$ and $H(x)=\sup_z(G(z)-M\|z-x\|^2/2)$.

* The function $\Phi(z)=M\|z\|^2/4-G(z)$ is convex as a maximum of affine functions. The maximizing $z(x)$ uniquely minimizes $\Phi(z)+M\|z-2x\|^2/4$. Monotonicity of its subgradient gives $\|\Delta z\|^2\le2\langle\Delta z,\Delta x\rangle$. Thus $\nabla H=M(z(x)-x)$ by differentiating the attained maximum, and $\operatorname{Lip}(\nabla H)\le M$.
* At each site $G(x_i)\le H(x_i)\le w_i$, by taking $z=x_i$ for the lower bound and retaining only index $i$ for the upper bound. For $j>0$, the $j$ term in $G(x_i)$ is at least $b(x_i)+\delta-\sigma-L^2/M>b(x_i)-\delta$, since soft thresholding is 1-Lipschitz. The origin term also exceeds $b(x_i)-\delta$ by $|b(x_i)|\le(L\|x_i\|-\delta)_+$ and $L^2/M<2\delta$.
* The same soft bound gives $w_j+M\|x_j\|^2/4>0$ for $j>0$. In fact that quantity is at least $\min(\delta-\sigma,2\delta-\sigma-L^2/M)$. Thus $G(0)=H(0)=0$ and $z(0)=0$. The stationary objective $q+H$ has curvature in $[1,4]$ globally and fits every reading with strict slack.

For each fixed $u$ take a countable uniformly dense subset of the admissible stationary objectives normalized to zero at zero, restricted to the closed ball. Such a subset exists by separability of continuous functions there. Choose one global representative of each and clip the **same** field $y$ to that representative's error intervals. Expected safety forces zero output almost surely on each stationary instance. Intersect these countably many probability-one sets of tapes. On any good list the strict slack allows a representative reproducing all its replies, forcing zero output. This handles random sites without choosing the scored objective after the tape.

Now average over $u$ uniform and independent. There are at most $2080$ unordered chords. On each one failure requires $|U_1|\ge\sqrt{3\delta}/g>.40457$ for a uniform sphere coordinate. The union probability is below $.00413$. For a directed check take $t=.40457$, $v=1-t^2$. Three integrations by parts, dropping the final negative remainder, give
$$
 \int_t^1(1-x^2)^{62.5}dx\le
 \frac{v^{63.5}}{127t}\left(1-\frac v{129t^2}+\frac{3v^2}{129\cdot131t^4}\right).
$$
Use $\sqrt v<.91451$ and multiply by $2080\cdot2\cdot4^{63}(63!)^2/(3.14159\cdot126!)$ to get less than $.004127$. Averaging supplies one fixed $u$ with movement probability below $.00413$. Fractional decrease is bounded by the movement indicator even if the output can regress.

## Adaptive rule

Take 62 orthonormal Haar directions $a_i$, write $\bar a$ for their mean and put $V=\operatorname{span}\{a_i-\bar a\}$. Then
$$
 \widehat g=-\sum_i y(a_i)(a_i-\bar a)=g\Pi_Vu+e,\quad
 \|e\|\le\sqrt{62}\,\delta,\quad p=\|\Pi_Vu\|^2\sim\operatorname{Beta}(30.5,33.5).
$$
The centering cancels any allowed offset. Normalize the estimate to $w$ with any unit fallback in $V$. Query $\pm hw$ with $h=\sqrt{8\delta/3}$ and set
$$
 m=\left[\frac{y(-hw)-y(hw)}{2h}-\frac\delta h-\frac34 h\right]_+ .
$$
If $m>0$ then $m\le-\nabla f(0)^\top w$ on the full class by the curvature bounds. Hence either $X=mw/4$ or $X=\min(1,m/2)w$ is safe by smoothness and $\|\nabla f(0)\|\le4$.

On $p\ge.44$ the estimate has positive dot product with $\Pi_Vu$. Its perpendicular error bounds the sine of its angle, giving
$$
 c=g u^\top w\ge\sqrt{.44g^2-62\delta^2}>.11858,\qquad
 c\ge m\ge c-\sqrt{6\delta}>.01559 .
$$
For a step of length $s$ the decrease is $cs-1.25s^2$. With $s=m/4$ this increases throughout $.01559\le m\le c$. For the optional half step the minimum is at an endpoint by concavity. The endpoint $m=c$ gives $3c^2/16$, exceeding the value at $m=.01559$ for all $c>.11858$. Consequently the expected fractions exceed $.0491$ and $.0940$, respectively, using $\Pr(p\ge.44)>.718$.

A rational check for the last probability uses unimodality of the density. On $[.44,.90]$ sum the smaller endpoint density over 2,000 equal intervals and multiply by the interval width. The following lower sum exceeds $.7187$.

```python
from math import factorial as fac, isqrt
from fractions import Fraction
d = 100000
def endpoint(n):
    return n**29 * (d-n)**32 * isqrt(n*(d-n)*10**20)
s = sum(min(endpoint(n), endpoint(n+23)) for n in range(44000,90000,23))
c = Fraction(4**63 * fac(30)*fac(33)*fac(63)*100000, 314160*fac(60)*fac(66))
assert 23*c*s/(d**63 * 10**10) > Fraction(7187,10000)
```

## What transfers to absolute gap

For this scored family the conversion is exact since $\Delta$ is constant. Every safe fixed batch has worst expected final gap above $.0064532376$, while the quarter-step adaptive upper is below $.00616248$. The fixed lower remains valid on any larger scoring class containing this family.

The adaptive upper fails even on all quadratics with the **same** starting gap. Take $f(x)=\|x\|^2/2-\sqrt{2\Delta}\,u^\top x$. Give exact pilots, then errors $(-\delta,+\delta)$ at the pair. This makes $m=[\sqrt{2\Delta p}-\sqrt{6\delta}]_+$. Movement requires $p>3\delta/\Delta>.8184$. By the beta moments its probability is at most
$$
 \prod_{j=0}^{15}\frac{30.5+j}{.8184(64+j)}<.001 .
$$
Hence even with this fixed gap, the same algorithm can have expected final gap above $.999\Delta$. Safety persists.
