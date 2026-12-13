# Safe progress from paired probes and one final reading

**Guarantee.** Fix a differentiable 1-strongly convex, 4-smooth objective on $\mathbb R^d$ before private randomness. Its minimizer is in the unit ball. Queries and the output stay in that ball. All reports have absolute error at most $\delta$, including the free $y(0)=0$. Errors can depend on the observed queries and their history. Only the progress guarantee assumes the gap $G=f(0)-\min f$ is in $[D,2D]$, with known $0<D\le0.1$. Safety holds pathwise even when $G=0$.

Let $\varepsilon=\delta/D\le1/24$, $t=d\varepsilon^2\ge1$ and $q=\Pr\{|U_1|\ge12\varepsilon\}$ for a uniform unit vector $U$. With at most $k=\lfloor d/2\rfloor$ paid readings in two batches, the orthogonal version satisfies
$$
 \inf_{f,\,\mathrm{errors}}\frac{\mathbb E[f(0)-f(X)]}{G}
 \ \ge\ [q/80-2\varepsilon]_+ .
$$
An independent-direction version uses $O(d^2)$ arithmetic and replaces $80$ by $5120$. Both guarantee $\Omega(t^{-1/2}e^{-72t})$ for $1\ll t\ll\log d$. The exponent is a sufficient bound. The finite guarantee can be zero in moderate dimensions.

## Algorithm

Set $m=\lfloor(k-1)/2\rfloor$, $B=\sqrt{2D}$, $h=B/6$ and $a=1/(64d\varepsilon)$.

1. Draw $m$ columns $u_i$ of a private Haar orthogonal frame. Read $y(-hu_i)$ and $y(hu_i)$ for all $i$. For $w_i=y(-hu_i)-y(hu_i)$ set $v_i=\operatorname{sign}(w_i)\mathbf 1\{|w_i|\ge4\delta\}$.
2. Form $x=Ba\sum_i v_i u_i$. Read $y(x)$ and return $X=x$ if $y(x)\le-2\delta$. Otherwise return $X=0$. A zero candidate needs no reading.

The norm is at most $Ba\sqrt m\le B/(128\sqrt t)$. Passing the final check implies $f(x)\le-\delta\le f(0)$. Rejection costs at most $4\delta$ in clean decrease relative to the candidate, since any true decrease of $4\delta$ or greater passes.

## Expected decrease without independence of the reports

Write $p=-\nabla f(0)/B$. Strong convexity gives $\|p\|\ge1$. Define $r$ by
$$
 \frac{f(-hu)-f(hu)}{2hB}=p^\top u+r(u).
$$
The residual is odd and $1/4$-Lipschitz on the Euclidean unit ball. Indeed, $f(x)-5\|x\|^2/4$ has $3/2$-Lipschitz gradient by the curvature bounds (equivalently, smooth by convolution first and pass to the limit). Its quadratic correction cancels from the difference, and differentiating in $u$ bounds $\|\nabla r(u)\|$ by $3h/(2B)=1/4$. Report error after this normalization is at most $3\varepsilon$ and the selection threshold is $6\varepsilon$.

Let $e=p/\|p\|$ and $z=e^\top u$. Call a direction favorable when $|z|\ge12\varepsilon$ and
$\operatorname{sign}(z)r(u)\ge-|z|/4$. Its probability is at least $q/2$. To see this, pair $u$ with $u'=2ze-u$ at the same latitude. Oddness and the Lipschitz bound imply $|r(u)+r(u')|\le |z|/2$. At least one member meets the residual condition. A favorable direction forces $v=\operatorname{sign}(z)$ regardless of the errors.

For every direction and all reports, writing $I$ for the favorable indicator,
$$
 v p^\top u-2av^2
 \ge (12\varepsilon-2a)I-
           (|r(u)|-3\varepsilon+2a)_+ .
$$
Indeed every selected direction satisfies $v p^\top u\ge3\varepsilon-|r(u)|$. The integrated residual bound below shows that the subtracted term has expectation at most $\varepsilon q$. Thus the left side has mean at least $4\varepsilon q$. This bound uses only uniform marginal directions and remains valid if every report depends on every direction.

Orthogonality and smoothness give
$$
 \frac{f(0)-f(x)}{2D}\ge
 a\sum_{i=1}^m(v_i p^\top u_i-2a v_i^2).
$$
Taking expectations and using $m\ge d/5$ (here $d\ge576$) gives at least $q/80$. Apply the final check and $G\le2D$ to obtain the claim.

## Integrated residual bound

For an odd Euclidean $1/4$-Lipschitz function on the sphere, $|r(U)|$ is stochastically dominated by $|U_1|/4$. For $0<s<1/4$, the set $A=\{r\ge s\}$ and its antipode are at geodesic distance at least $2\arcsin(4s)$ by the chord distance bound. Their open $\arcsin(4s)$ neighborhoods are disjoint and have the same area. By [Lévy's spherical isoperimetric theorem, Theorem 14.1 in Barvinok's notes](https://sites.lsa.umich.edu/barvinok/wp-content/uploads/sites/1434/2025/05/total710.pdf#page=57), a cap of the same area as $A$ also expands to at most a hemisphere at that radius. Hence $\Pr(A)\le\Pr(U_1\ge4s)$. Oddness gives the two-sided claim.

Let $\rho(s)=c_d(1-s^2)^{(d-3)/2}$ be the density of $|U_1|$ on $(0,1)$. Put
$$
 \lambda=12\varepsilon,\quad b=\lambda-8a,\quad
 c=\lambda+1/(12d\varepsilon).
$$
For $s\ge b$, $\rho(s)\le\rho(b)\exp[-(d-3)b(s-b)]$ by log differentiation. Thus
$$
 \mathbb E (|r(U)|-3\varepsilon+2a)_+
 \le \tfrac14\mathbb E(|U_1|-b)_+
 \le \frac{\rho(b)}{4((d-3)b)^2}.
$$
Here $(d-3)b\ge11d\varepsilon$, $c<0.51$ and $d(c^2-b^2)\le5$. Consequently
$$
 \rho(b)/\rho(c)\le\exp\{5/[2(1-0.51^2)]\}<36,
 \qquad q\ge\rho(c)/(12d\varepsilon).
$$
Combining yields an upper bound $432q/(484d\varepsilon)\le\varepsilon q$.

Finally $c_d\asymp\sqrt d$ by the sphere density formula. For $1\ll t\ll\log d$, $dc^2=144t+2+O(1/t)$ and $dc^4=o(1)$. The same lower bound on $q$ gives $q\gtrsim e^{-72t}/\sqrt t$, while $\varepsilon=o(q)$.

## Independent directions with quadratic arithmetic cost

Draw $u_i$ independently and uniformly from the sphere. Replace $a$ in the candidate by $a/64$ and return zero without a final query if the candidate is outside the unit ball. Directions can be generated and accumulated one pair at a time using $O(d)$ working memory.

For the matrix $U$ with these columns, the event $E=\{\|U\|_{\rm op}\le8\}$ fails with probability at most $e^{-d/4}$. Indeed write $U$ by normalizing columns of a standard Gaussian $d\times m$ matrix $Z$. A $1/2$-net of the unit sphere in $\mathbb R^m$ with at most $5^m$ points and the chi-square Chernoff bound give
$$
 \Pr(\|Z\|_{\rm op}>4\sqrt d)\le5^m e^{-(3-\log4)d/2},\qquad
 \Pr(\min_i\|Z_i\|<\sqrt d/2)\le m e^{-(\log4-3/4)d/2}.
$$
The sum is at most $e^{-d/4}$ for $d\ge576$. Also $q\ge(1/20)(1-0.55^2)^{(d-3)/2}$ by integrating from $0.5$ to $0.55$, so $\Pr(E^c)\le q/100$.

On $E$ the norm check passes and the same smoothness estimate holds with outer coefficient $a/64$ and unchanged inner penalty $2av_i^2$. Off $E$ final decrease is nonnegative by safety. Multiplying the pointwise estimate by $\mathbf 1_E$ preserves the bound $4\varepsilon q$ per direction in expectation, since $\mathbb E[I\mathbf 1_E]\ge(1/2-1/100)q$ and the integrated residual term can only shrink. This proves the claimed constant $5120$ without computing a matrix norm.
