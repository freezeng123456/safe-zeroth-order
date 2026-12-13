# Protecting the output with the last block

The [guard](../feedback_finite/reserve.md) previously returned zero whenever its error budget overwhelmed the measured descent. A later block can already price the movement of its center. Use its existing values and the free report at zero. The operation below takes linear time per trial coefficient after collecting the block, plus the cost of forming one output. No new calls are needed.

## Upper bound with two scalar invariants

Assume $f$ has Hessian between $I$ and $4I$ almost everywhere and Lipschitz gradient on the whole space. The last $m$ sites are $x_i=z+h a_i$, for orthonormal $a_i$ perpendicular to $z$, with reports $y_i$ within $\delta$ of the truth. The report at zero is zero with the same accuracy. Set
$$
 b=\frac1m\sum x_i,\quad d_i=x_i-b,\quad
 u=\|b\|^2=\|z\|^2+h^2/m,\quad r^2=\|d_i\|^2=h^2(1-1/m).
$$
For **any** signed weights $w$, define
$$
 a=\sum w_i,\quad W=\sum w_i d_i,\quad v=\|W\|^2=h^2\sum (w_i-a/m)^2,\quad X=ab+W .
$$
Set $T=a(a-1)u+v$ and $N=\sqrt{T^2+4(1-a)_+uv}$. Then
$$
 f(X)-f(0)\le D(w)=w^\top y+\delta(\|w\|_1+|a|)
 +1.25(T-ar^2)+.75(N+r^2\|w\|_1).
$$
This includes $a>1$ and weights of both signs. For $a=1$ the right side simplifies to
$$
 w^\top y+\delta-1.25r^2+2h^2\|w-\mathbf1/m\|^2+(\delta+.75r^2)\|w\|_1 .
$$

**Proof.** The Gram matrix of the paid sites is $h^2 I+\|z\|^2\mathbf1\mathbf1^\top$. Its inverse has nonpositive off-diagonal entries and positive row sums. Thus the [nonobtuse simplex bound](step.md) applies with $Z=XX^\top-\sum w_i x_i x_i^\top$. Decompose $Z$ as
$$
 a(a-1)bb^\top+(a-1)(bW^\top+Wb^\top)+WW^\top-\sum w_i d_i d_i^\top.
$$
The first three terms act in the plane of $b,W$, which are perpendicular. Their two eigenvalues, padded with a zero if necessary, have trace $T$ and product $(a-1)uv$. Their absolute sum is $N$. The remainder has trace $-ar^2$ and nuclear norm at most $r^2\|w\|_1$. Substitution proves the bound. One can also prove the $a=1$ formula by Taylor bounds at $b$.

## Algorithm

For the usual fresh gradient coefficient $t$ and desired scaling $a$ of the center, try
$$
 w_i=\frac{a}{m}-\frac{t(y_i-\bar y)}{4h^2}.
$$
The output includes $ah\bar a$ where $\bar a=m^{-1}\sum a_i$. This small additional displacement puts the point in the span of the actual sites. At $a=1$ the minimizer of $D$ under the sum constraint has
$$
 w_i=\operatorname{soft}(\nu-y_i,\delta+.75r^2)/(4h^2),
 \qquad \sum_i w_i=1,
$$
by the convex optimality conditions. Here $\operatorname{soft}(x,s)=\operatorname{sign}(x)(|x|-s)_+$. Find the common shift by bisection.

[Code](block.py) first accepts the proposed weights when $D<0$ and $a^2u+v\le.99^2$. Otherwise use the centered minimizer if certified and legal, or zero. Bisect the segment from there toward the proposal, keeping a certified endpoint. This only requires testing each trial. No global optimality on the segment is assumed. If the margin is smaller than $.005\|X\|^2$, return $.99X$ and use
$$ f(.99X)-f(0)\le .99D-.00495\|X\|^2 $$
by strong convexity. In particular the final guaranteed decrease is at least .00495 times the squared norm of the returned point. All proofs are in real arithmetic. The code uses a floating-point cushion, which does not constitute a rigorous interval certificate.

When applied only on rejections in [solve_noise](../feedback_finite/solver.py), this replacement preserves the established worst expected bounds because it can only improve over the former return of zero. Use **solve_late(read, d, seed=...)** from [block.py](block.py). Its first result has the same fields as the previous solver. The flag records rejection by the original guard. The second result is the computed change bound for a replacement or None on original acceptance.

## Tests and adverse cases

Both earlier near-start examples improve. The [paired replay](block_check.log) verifies every paid site against its earlier trajectory. The fraction regained compares the improvement over the origin with that of the original unguarded point.

| Dimension and seed | Calls | Starting gap | Unguarded | Late | Regained | Guaranteed decrease, rounded down |
|---|---:|---:|---:|---:|---:|---:|
| 2,048 · 103 | 1,024 | 0 | .000001228 | 0 | inapplicable | 0 |
| 2,048 · 109 | 1,024 | .000058475 | .000026908 | .000026911 | 99.99% | .00001849 |
| 4,096 · 110 | 2,048 | .000162469 | .000087679 | .000092530 | 93.51% | .000000199 |

A [preliminary test](block_unbuffered.log) without the last shrinkage accepted the 4,096 case with a margin of only $8.7\cdot10^{-14}$. The [buffered version](block_check.py) also passed 2,250 randomized checks with signed weights and nonquadratic objectives. It moved 1,131 times.

At 4,096 the [first-block witness](stationary.py) uses the un-tilted frame. If the paid matrix in these coordinates is $hB$, set $H=\operatorname{diag}(l)$ and solve $(B\odot B)^\top l=2(y+e)/h^2$ with $|e_i|\le.95\delta$. The [observed range](stationary.log) of $l$ was 2.689 to 3.839, strictly inside the admissible interval. This is a compatible quadratic minimized at zero on those first readings. Any guaranteed strict improvement there requires additional information. Already-paid later blocks supply it.

**Exploratory replay at 128.** The [prior protocol](../feedback_finite/transfer/protocol.md) is unchanged. In [a separate analysis](../feedback_finite/transfer/post_block.py), use this last block on rejected cases with $a=\beta(Y)/1.141$, $t=1.156$ and otherwise retain the original output. If the block fails, retain the first-block fallback. Of 8,192 noisy boundary trajectories, 4,352 triggered a replacement. All 4,352 took a certified move. On these families no replacement was worse than the previous fallback. In each of eight boundary cells, at least **98.68%** of the average loss to the unprotected rule was recovered. All 2,048 noisy near-start cases still stayed at zero, including some that could have improved under the actual error law. [Paired differences, tails and worst losses](../feedback_finite/transfer/post_block.csv) · Raw replay (archived path `../feedback_finite/transfer/post_block.npz`). These observations motivated a new test. They are not prospective evidence.
