# Finite safety and the curvature band at 128 dimensions

The orthogonal pilot in the proposal works after clipping the output length to one. Its risk is below $.0060391$ by a refinement of spherical Poincaré. A regular simplex gives the claimed factor 61 directly. **The shortest proof with the stronger guarantee keeps the orthogonal pilot, uses the factor 62, and returns $\min(1,m/2)v$. Its worst expected gap is below $.005966$.**

Take $d=128$, $k=64$, $\delta=.02/\sqrt{128}$, $R=.63$, $D=.00648$. Require pathwise safety $f(X)\le f(0)$ on the global curvature class $[1,4]$ with minimizer in the unit ball. Score every function of curvature in $[2.45,2.55]$ and starting gap $0\le\Delta\le D$. The objective is fixed before the private draw. The zero report at zero allows an unknown true offset. All errors have magnitude at most $\delta$, and subsequent errors may react to the sites and history.

## Orthogonal pilot and safe step

Draw 62 orthonormal Haar axes $a_i$ and query $Ra_i$. Let $\bar a$ be their mean, $P$ the projection on the 61-dimensional span of $a_i-\bar a$, and
$$
 Z=-R^{-1}\sum_iY_i(a_i-\bar a),\qquad v=Z/\|Z\|.
$$
Use any unit fallback in that span if $Z=0$. With the last two calls query $\pm hv$, where $h=\sqrt{8\delta/3}$. Write $g=-\nabla f(0)$ and $s=g^\top v$. Use
$$
 m=\left[\frac{Y_--Y_+}{2h}-\delta/h-.75h\right]_+.
$$
On the full class the two Taylor remainders at $\pm hv$ are each in $[h^2/2,2h^2]$. Thus $m>0$ implies $s\ge m$. For any length $0\le t\le\min(1,m/2)$, smoothness gives $f(0)-f(tv)\ge st-2t^2\ge0$. Both $t=\min(1,m/2.55)$ and $t=\min(1,m/2)$ are safe. The cap matters outside the scored band. For $f(x)=2\|x\|^2-4u^\top x$ with unit $u$ and exact values, $m=[4\|Pu\|-\delta/h-.75h]_+$ exceeds $2.55$ with positive probability.

On the scored band the clean difference quotient differs from $s$ by at most $.025h$. Hence
$$
 [s-b]_+\le m\le[s-a]_+,\qquad
 a=.725h,\quad b=2\delta/h+.775h.
$$
Here $a>.04977$, $b=.1047048298\ldots$ and $b^2=.01096310138\ldots$. Also
$$
 4.9\Delta\le\|g\|^2\le5.1\Delta,\qquad s\le S=\sqrt{5.1D}<.182.
$$
These inequalities follow by minimizing the lower and upper quadratic models. Neither length is clipped on this band.

## First-moment guarantee from the pilot

Define the clean residual $r(u)$ by
$$
 r(u)=\frac{f(Ru)-f(0)+Rg^\top u-1.25R^2}{R},\qquad
 F(u)=r(u)-\mathbb E r(U),
$$
where $U$ is uniform on the unit sphere. Subtracting the midpoint quadratic leaves a gradient with Lipschitz constant $.05$, so the spherical gradient of $F$ has norm at most $.05R$. Write
$$
 B=.05R/\sqrt{127},\qquad N=\delta/R.
$$
Spherical Poincaré gives $\mathbb E F(U)^2\le B^2$. The constant part of the readings cancels. The map $w\mapsto\sum_i w_i(a_i-\bar a)$ has operator norm one since its Gram matrix is the centering projection. Thus, for errors $e_i$ of either sign,
$$
 A=\mathbb E\|Z-Pg\|^2
 \le\sum_i\mathbb E(F(a_i)+e_i/R)^2
 \le 62(B+N)^2=.00194512023\ldots.
$$
The last bound uses only marginal uniformity and $|e_i|\le\delta$. The rank 61 alone cannot replace 62 in this proof. Balanced errors with 31 entries of each sign $\pm\delta$ survive centering with squared norm $62\delta^2$.

Completing a scalar square gives $\|Pg\|^2-\|Z-Pg\|^2=2\|Z\|s-\|Z\|^2\le s_+^2$, including $Z=0$. Rotational invariance then yields
$$
 \mathbb E s_+^2\ge (61/128)4.9\Delta-A.
$$

## Stronger half step

For $s>b$, the length $t=m/2$ satisfies
$$
 (s-b)/2\le t\le(s-a)/2\le s/2.55,
$$
where the last inequality uses $.55S<2.55a$. Thus $st-2.55t^2/2$ increases over the allowed interval. The decrease is at least
$$
 \frac{s(s-b)}2-\frac{2.55(s-b)^2}8
 =(s^2-b^2)\frac{.18125s+.31875b}{s+b}.
$$
The ratio decreases with $s$ and its value at $S$ exceeds $.2315$. For $s\le b$, safety gives the same lower bound $.2315(s_+^2-b^2)$ since the right side is nonpositive. Consequently the expected final gap is at most
$$
 \Delta-.2315\big((61/128)4.9\Delta-62(B+N)^2-b^2\big).
$$
This increases in $\Delta$. Its value at $D$ is $.00596524$ to eight decimal places. The [fixed lower bound](finite_audit.md) exceeds $.0064532376$ and applies since its scored quadratics belong to this band.

## Two proofs for the proposed $m/2.55$ length

For $s>b$, $(s-b)/2.55\le t=m/2.55\le s/2.55$. The same quadratic model gives decrease at least $(s_+^2-b^2)/5.1$, valid also for $s\le b$ by safety. The gap bound is therefore
$$
 D-\big((61/128)4.9D-A-b^2\big)/5.1.
$$
The basic 62-factor estimate gives $.00604400179$, just above the proposed threshold. Either of the following arguments suffices.

**Regular simplex.** Take 62 unit vertices $a_i$ of a regular simplex in a random Haar 61-plane. Here $\sum_i a_i=0$ and $\sum_i a_i a_i^\top=(62/61)P$. Set $Z=-(61/62R)\sum_iY_i a_i$. The squared operator norm of the scaled synthesis map $w\mapsto(61/62)\sum_i w_i a_i$ is $61/62$. The same argument gives $A\le61(B+N)^2$ and a gap at most $.006037851$.

**Original orthogonal axes.** Decompose $F$ into its degree-one spherical harmonic and the orthogonal remainder. Denote their mean squares by $xB^2$ and $yB^2$. The degree-one and degree-two spherical Laplacian eigenvalues are 127 and 256, since degree $j$ has eigenvalue $j(j+126)$. The gradient energy gives $x+2y\le1$. If $x\le.94$, then $x+y\le.97$. Otherwise $y<.03$, and
$$
 \mathbb E|F(U)|\le B(.8\sqrt{x}+\sqrt y)<.974B.
$$
Indeed every nonzero linear form on this sphere has absolute first moment divided by root mean square equal to $2\sqrt{128}\,\Gamma(64)/(127\sqrt\pi\,\Gamma(63.5))=.79944444\ldots$. Expanding each squared error before taking an expectation now yields
$$
 A\le62\max\{(\sqrt{.97}B+N)^2,\ B^2+1.948BN+N^2\}<.001920.
$$
Substituting $.001920$ into the gap bound gives less than $.0060391$. No statistical independence of the noise is used.
