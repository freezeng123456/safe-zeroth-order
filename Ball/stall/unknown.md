# One responsive value without knowing the gap

[NumPy solver](solver.py) · [Implementation check](solver_check.md) · [Rates with a gap scale](README.md)

The [independent audit](unknown_audit.md) also covers bounded $t$. The mathematical policy sets the floating-point suppression threshold to zero. The wrapper discards differences that could be explained by roundoff. That can suppress genuinely tiny gains and removes the literal positive-progress conclusion for the numerical implementation. [Checks and negative controls](solver_check.md) record three concrete issues in the earlier code, corrected by the added filters. The current guards are numerical safeguards, without a formal roundoff certificate.

The solver knows $d$ and the absolute error bound $\delta=c/\sqrt d$. It needs no gap estimate or distribution of the errors. It has a single responsive query, which means that only one paid site depends on earlier values. All claims use the [original model](../README.md) and exact real arithmetic.

For $0<\delta$, $k=\lfloor d/2\rfloor$ and $d\ge12$ this single rule is safe for all runs. In the [fractional progress comparison](README.md), put $\epsilon=\delta/D$, $t=d\epsilon^2$ and allow $D\in(0,.1]$ to vary with dimension. As $\epsilon\to0$, the rule attains all three orders in that table without being told $D$. For $t\gg\log d$ it also gets the sharp leading exponent $3/2$. It guarantees positive expected decrease for each $\Delta>2\delta$ when $\delta\le1/8$. The intermediate-rate proof has large constants. It is not a finite-dimension performance estimate.

## Sites and update

1. Spend two probes on one independent uniform direction. With probability one half use the [antipodal high-noise pair](upper_audit.md#two-calls-attain-the-exponent). Otherwise use the [two-site detector](thresholds.md) with its two equiprobable spacings. Cap each radius at one. For sites $-av,bv$ compute a lower bound on $-\nabla f(0)^\top v$ by
$$
 p=\frac{y(-av)-y(bv)-2\delta-2a^2+b^2/2}{a+b}.
$$
Also compute the opposite bound by reflection. A positive bound $p$ gives a candidate $pv/4$ in the appropriate direction with guaranteed decrease $p^2/8$.
2. Use the other $m=k-3$ first-batch values at $h v_i$ on a private Haar frame. Let $h_0=\min(1/2,\sqrt{c/2})$. Choose $h=h_0 2^{-j/2}$ with $\Pr(j=0)=.8$, $\Pr(j=l)=.2\,2^{-l}$ for $l\ge1$. The implementation caps $j$ at $16+2\operatorname{bitlength}(d)$. Compute
$$
 Z_i=(\bar y-y_i)/h,\qquad
 W_i=\operatorname{sign}(Z_i)\min\{|Z_i|,2(|Z_i|-3\delta/h)_+\}.
$$
This is firm thresholding. Strong coordinates keep their full measured magnitude.
3. Project $x=\sum W_i v_i/4$ to the unit ball and buy one report there. For $r=\|x\|>0$ and $C=-y(x)-2\delta$, a lower bound on the decrease at $sx$ is
$$
 B(s)=
 \begin{cases}
 s[C+(1-s)r^2/2],&0\le s\le1,\\
 s[C-2(s-1)r^2],&1\le s\le1/r .
 \end{cases}
$$
Maximize these two quadratics on their respective intervals. Compare this certificate with the independent pair's certificate and zero. Return the candidate with greatest certified decrease. For $r=0$ ignore the last reading. In the exact-data implementation the pair is omitted and its calls transferred to the pilot. The asymptotic unknown-scale claims here assume **positive** $\delta$.

The first branch of $B$ is strong convexity along the segment. The second applies convexity to $2\|x\|^2-f(x)$ with the trial point between zero and the extrapolation. Thus this comparison guarantees safety on every run. Since $B(1)=C$, the returned decrease is at least $f(0)-f(x)-4\delta$. It is also at least the independent pair's certified decrease. The latter proves the sharp high-noise exponent and the strict-progress claim. The extra pair is included in the budget and does not share directions with the pilot.

## Why one pilot works across scales

Set $B_0=\sqrt{2D}$, $p=-\nabla f(0)/B_0$, $p_i=p^\top v_i$. Then $1\le\|p\|\le\sqrt8$ by the two curvature inequalities. Put $w_i=W_i/B_0$ and $z_i=Z_i/B_0$. Smoothness and nonexpansiveness of projection about $-\nabla f(0)/4$ imply
$$
 \frac{f(0)-f(x)}{D}\ge
 \tfrac12\sum_i(p_iw_i-w_i^2/2).
 \tag{1}
$$
The comparison point in this square completion is in the unit ball even if the raw candidate is not.

When $t\to0$ condition on $j=0$. The centered difference vector has expected squared error from the projected negative gradient $O(D/d+h^2+d\delta^2/h^2)$. The first term is the missing average coordinate, with squared expectation $\|\nabla f(0)\|^2/d$. The second uses spherical Poincaré on the Taylor remainder divided by $h$, which is $(3/2)h$-Lipschitz after subtracting $1.25h^2\|v\|^2$ before restriction to the sphere. The empirical mean minimizes squared deviations. Centering the errors removes the initial offset and costs at most $\sqrt m\,\delta/h$ in norm. The shrinkage changes each coordinate by at most $3\delta/h$. Since $h^2=c/2$ eventually and $c/D=\sqrt t\to0$, $\mathbb E\sum_i(w_i-p_i)^2=o(1)$. Equation (1), $\mathbb E\sum p_i^2=(m/d)\|p\|^2$ and the final check prove constant expected fractional progress.

## Rare coordinates at intermediate noise

Assume $1\ll t\ll\log d$. There is a level $j\ge1$ with
$$
 512\le R=B_0/h\le512\sqrt2 .
$$
Indeed $B_0/h_0\le2$ eventually and each level raises the ratio by $\sqrt2$. Its probability is at least a constant times $1/\sqrt t$, since $2^{-j}=2D/(R^2 h_0^2)$ and $h_0^2\le c/2$. The cap on $j$ does not bind there. The wide constant range simplifies a tail comparison. The algorithm does not set $R$ or know this level.

Condition on that level. Write $A=R\epsilon$, so $z_i$ has deterministic error from reporting bounded by $A$ after centering, and the threshold is $1.5A$. Define the clean normalized residual
$$
 l(v)=\frac{f(hv)-f(0)-h\nabla f(0)^\top v-1.25h^2\|v\|^2}{hB_0}.
$$
It is $L=1.5/R$ Lipschitz on the unit ball. With bars denoting the average over the $m$ directions,
$$
 |z_i-p_i|\le A+U_i,\qquad
 U_i=|\bar p|+|l(v_i)-M|+|\bar l-M|,
$$
where $M$ is a median under one uniform direction. We give details of a useful bound, for all sufficiently large $d$ and $x>0$,
$$
 \Pr(U_i>x)\le C_0\exp\{-d x^2/(144 L^2)\}. \tag{2}
$$
By [spherical isoperimetry](algorithm.md#integrated-residual-bound), $\Pr(|l(v_i)-M|>s)\le2\exp(-(d-2)s^2/(2L^2))$ for $0\le s\le2L$ and zero beyond. Indeed a geodesic $s/L$ neighborhood of a median half-set leaves at most the complementary polar cap for $s/L\le\pi/2$, whose measure is at most $\cos(s/L)^{d-2}$, and leaves no positive area above $\pi/2$. Integrating gives a bounded moment of $\exp[d(l-M)^2/(16L^2)]$. Jensen gives the same bound for $\bar l$ irrespective of dependence. The vector $\sum v_i/m$ is uniform of norm $m^{-1/2}$. Thus $\bar p$ has an even smaller tail at large $d$, by the same bound with Lipschitz constant $\|p\|/\sqrt m$. Sum the three bounds at $x/3$.

On $U_i\le A/4$, the error is at most $1.25A$. All retained coordinates therefore have the correct sign and $|w_i|\le2|p_i|$, so they contribute nonnegatively to (1). If also $|p_i|\ge4A$ then $|w_i|/|p_i|$ lies in $[.625,1.3125]$. This gives contribution at least $A^2$ before the outside factor. On the exceptional event,
$$
 p_iw_i-w_i^2/2\ge-\tfrac12(A+U_i)^2,
$$
because $w_i$ lies between zero and $z_i$, the quadratic is concave, and its value at $z_i$ is $(p_i^2-(z_i-p_i)^2)/2$.

The sphere density on $[4A,4.01A]$ gives $\Pr(|p_i|\ge4A)\ge e^{-10dA^2}$ eventually, since $\|p\|\ge1$, $A\to0$ and $dA^2\to\infty$. By (2) and $1/(2304L^2)>49$, the expected penalty including missed favorable events is $O((A^2+1/d)e^{-49dA^2})$. This follows by integrating the tail above $A/4$. Thus each expected summand in (1) is at least $A^2e^{-10dA^2}/2$. The $m$ expectations add without any independence assumption on replies. The final-check penalty $4\epsilon$ is negligible since $t=o(\log d)$ and $dA^2=R^2t$. Multiplying by the probability of this level leaves $\exp[-O(t)]$ expected fractional progress. The [adaptive information bound](information.md) proves matching order of the exponent.
