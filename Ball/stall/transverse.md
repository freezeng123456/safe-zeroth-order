# A fixed-batch obstruction on the orthogonal complement

Under the [same safety conditions](span.md), at $d=128,k=64,\delta=.02/\sqrt{128},D=.00648$, each private fixed batch has a scored quadratic and fixed error field on which
$$
 \Pr(X\ne0)<2.26\cdot10^{-10},\qquad
 \mathbb E[f(X)-\min f]>D-1.464\cdot10^{-12}.
$$
These inequalities allow arbitrary decoding and safety only in expectation on each admissible stationary instance. They concern a different spectrum from the [adaptive lower bound](span.md). A direct chord test gives movement below $10^{-7}$. Evaluating the interpolation envelope more carefully gives the stronger result using planes through query triples. See the [rational checks](transverse_check.py).

## Scored objective and field

Write $\gamma=\sqrt{2D}$, $e=.00176775<\delta$, $M=3/2$. For a fixed unit vector $u$, decompose $x=tu+s$ with $t=u^\top x$ and $s=Qx$ in $u^\perp$. Set
$$
 q(x)=\tfrac12 t^2+1.25\|s\|^2,\qquad
 f(x)=q(x)-\gamma t,\qquad
 y(x)=q(x)+b(t),\qquad
 b(t)=\operatorname{sign}(-\gamma t)(|\gamma t|-e)_+ .
$$
The minimizer is $\gamma u$, the starting gap is $D$, and $y(0)=0$. Consider the supplied origin $x_0$ and any fixed paid list $x_1,\dots,x_{64}$, padding with repeats if needed. Let $t_i,s_i,b_i$ denote their components and residual reports.

For comparison, suppose $|u^\top d|\le .53886\|d\|$ on every chord $d=x_i-x_j$. In the projected coordinates the linear residual has slopes bounded by $\gamma\cdot.53886/\sqrt{1-.53886^2}<\sqrt{2Me}$. The [fixed envelope argument](finite_audit.md#arbitrary-private-fixed-batch) applies in $u^\perp$ to these sites with noise radius $e$ and the given soft thresholding. Indeed only the chord bounds and the residual sizes relative to the origin are used there. The resulting stationary perturbation $H(s)$ leaves the $t$ curvature at 1. A two-sided cap bound for $\binom{65}2$ chords gives the $10^{-7}$ comparison.

## A stronger sufficient test

Use the following two conditions instead.

1. For each paid site, $t_j\le c_1\|x_j\|$ with $c_1=.56145$. This is one-sided.
2. For each triple of sites, the projection of $u$ onto the span of their differences has norm at most $c_2=.64597$. This includes any smaller spans from degeneracies.

Put $L_a=\gamma c_a/\sqrt{1-c_a^2}$ for $a=1,2$. The checks give $L_1^2<(9/4)Me$ and $L_2^2<(7/2)Me$. The second condition gives $\gamma |u^\top d|\le L_2\|Qd\|$ for every vector in a tested span, including a sum of two chords with common endpoint.

In $u^\perp$ take $w_0=-e/4$ and $w_j=b_j+e$ for $j>0$. Define
$$
 G(z)=\min_j\{w_j+\tfrac M4\|z-s_j\|^2\},\qquad
 H(s)=\sup_z\{G(z)-\tfrac M2\|z-s\|^2\}.
$$
As in the [envelope proof](finite_audit.md#arbitrary-private-fixed-batch), the maximizing $z(s)$ is unique and $\nabla H=M(z(s)-s)$ has Lipschitz constant $M$. In brief, $M\|z\|^2/4-G(z)$ is convex and the optimality condition gives $\|\Delta z\|^2\le 2\langle\Delta z,\Delta s\rangle$.

The origin satisfies $G(0)=w_0$. Indeed, for $b_j<0$,
$$
 w_j+\tfrac M4\|s_j\|^2
 \ge 2e-L_1\|s_j\|+\tfrac M4\|s_j\|^2
 \ge 2e-L_1^2/M>-e/4,
$$
and $b_j\ge0$ is immediate. The index 0 then forces $H(0)=w_0$ and $z(0)=0$. At each other site $H(s_i)\le w_i$ by retaining index $i$. It remains to show $H(s_i)\ge b_i-e$.

## Dual formula and two-chord bound

Fix a paid index $i$. For a probability vector $\lambda$ on the indices, let $J$ have law $\lambda$. Define $r_j=s_i-s_j$, $Z_j=-\gamma(t_i-t_j)$, $D_j=b_i+e-w_j$ and
$$
 C=\mathbb E_\lambda\|r_J\|^2+\|\mathbb E_\lambda r_J\|^2 .
$$
The exact shortfall is
$$
 b_i+e-H(s_i)=\max_\lambda\left(\mathbb E_\lambda D_J-\tfrac M4 C\right).
$$
To see this, put $z=s_i+h$, express the minimum over $j$ as a minimum over the compact probability simplex and interchange that minimum with the concave supremum in $h$ by the minimax theorem. The maximizing $h$ for fixed $\lambda$ is $\mathbb E_\lambda r_J$.

For any chosen active subset with mass $\beta>0$, write $A,m$ for the conditional second moment of $r_J$ and its conditional mean. Independently draw $J,K$ from that conditional law. The second test applied to $(x_i-x_J)+(x_i-x_K)$ gives
$$
 2\mathbb E[Z_J\mid\mathrm{active}]
 \le L_2 \mathbb E\|r_J+r_K\|
 \le L_2\sqrt{2(A+\|m\|^2)} .
$$
The complementary mass can partially cancel the mean. Minimizing over its conditional mean and using nonnegative variance gives
$$
 C\ge \beta A+\frac{\beta^2}{2-\beta}\|m\|^2
 \ge \frac{\beta}{2-\beta}(A+\|m\|^2),
$$
where the last step uses $A\ge\|m\|^2$. Completing the square thus yields
$$
 \beta\mathbb E[Z_J\mid\mathrm{active}]-\tfrac M4 C
 \le \beta(2-\beta)\frac{L_2^2}{2M}.
$$
For zero active mass the same bound holds with the first term zero.

For $j>0$ with $D_j>0$, monotonicity and the unit Lipschitz constant of soft thresholding give $D_j=b_i-b_j\le Z_j$. Make precisely those paid indices active and handle the origin as follows.

* If $b_i>0$, include index 0 as active too. Then $D_0=Z_0+e/4$. The shortfall is at most $e/4+L_2^2/(2M)<2e$.
* If $b_i\le0$, leave 0 inactive. Then $D_0\le5e/4$. The shortfall divided by $e$ is at most
$$
 \tfrac54(1-\beta)+\tfrac74\beta(2-\beta)
 \le \tfrac74+\tfrac{25}{112}<2 .
$$

This proves $|H(s_i)-b_i|\le e$ at every site. Therefore $q(x)+H(Qx)$ is a global stationary function with curvature in $[1,4]$ fitting all reports with strict slack. For each fixed $u$, use a countable uniformly dense subset of the admissible stationary objectives on the closed ball and clip the fixed report field to each representative's allowed intervals. Intersect their probability-one sets of tapes returning zero. On a good tape strict slack permits a representative reproducing all replies, so the original output is zero too. This is the same expected-safety argument as in the [adaptive proof](span.md).

## Probability

For uniform $u$ independent of a fixed design, each tested plane has squared projection distributed as $\operatorname{Beta}(1,63)$, or stochastically smaller in lower dimension. The two failure probabilities by union bounds are at most
$$
 64\,\frac{4^{63}(63!)^2}{\pi(126)!}\frac{(1-c_1^2)^{63.5}}{127c_1}
 <1.527\cdot10^{-10},
 \qquad
 \binom{65}3(1-c_2^2)^{63}<7.318\cdot10^{-11}.
$$
The first uses the positive spherical cap, bounding its integral by inserting $x/c_1$ on $[c_1,1]$. Average also over the private design. Some fixed $u$ has movement probability below the stated sum bound. The gap equals $D$ whenever the output is zero and is nonnegative otherwise, proving the claim.
