# A safe two-batch separation with exact readings

At 128 dimensions, a supplied zero and 64 paid calls, this rule has worst expected gap **below .253790** on the [continuum](../../continuum.md) with exact readings. The [nonadaptive lower bound](../fixed.py) is **above .253867** on the same family. The safety guarantee covers the full class with known error bound, including reactive errors. The numerical guarantee here uses exact readings and a different rule from the [noisy retained-axis policy](../README.md).

Solver (archived path `solver.py`) · Rational verification (archived path `verify.py`) · Output (archived path `verify.log`)

## Policy and safety

Use the same constants $A=.233$, $E=A+1/6$, $B=.541$, $C=3.123$ and signals $\psi_i(t)=1.5t-\phi_i(t)$ as the continuum. Draw a private orthonormal Haar frame with 63 pilot axes and a fresh axis $v$. Read each pilot at radius $A$ and form
$$
 z_0=\sum_{j=1}^{63}v_j(A^2/2-y_j)/(1.5A),\qquad m=\|z_0\|.
$$
Outside $m\in[.48,.88]$ spend the final call at zero and stay. Otherwise put $u=z_0/m$, query $x=.92u+.02v$, and stay if the report satisfies $y+2\delta>-.156$ for per-report error allowance $\delta$. With $D=\|x\|^2/2$, $t=.92m$, $p=m^2$, compute
$$
 \Delta(t)=\psi_B(t)-\psi_A(t),\quad w=\frac{D-y-\psi_A(t)}{\Delta(t)},\quad r=\operatorname{clip}_{[0,1]}w.
$$
Return $s_r u+bv$ with
$$
 s_r=m\frac{1+(C-1)r}{1+3pr},\qquad b=-.018\,\mathbf1_{\{w<0\}} .
$$
The length $s_r$ is between $m$ and $Cm/(1+3p)\le C/(2\sqrt3)<.92$, and both endpoints exceed $.46$. The second endpoint is at least $m$ for $p\le(C-1)/3$ and at least $C/4$ for larger p. The output is in the ball.

For every allowed objective, acceptance gives $f(x)-f(0)\le-.156$. With $a=s_r/.92\in[1/2,1]$, strong convexity gives
$$
 f(ax)-f(0)\le -.156a-Da(1-a)\le-.156.
$$
Check the two endpoints for the last inequality. Since $f(0)-f_*\le2$, smoothness gives $\|\nabla f(ax)\|\le\sqrt{8(f(ax)-f_*)}\le4$. The output differs from $ax$ by at most $.038$. Its increase from zero is at most $-.156+4(.038)+2(.038)^2<0$. This guard needs no further calls.

## Risk with exact observations

Now $z_0=Pe$ exactly. Write $z=e^\top v$. We have $p\sim\operatorname{Beta}(31.5,32.5)$ and $\mathbb E[z^2\mid p]=(1-p)/65$. On the retained range $G=\{.48\le m\le.88\}$, the arguments $t+.02z$ are above $E$ and the two signals satisfy $\psi_B\ge\psi_A$ there. In particular $y\le D-\psi_A(.92\cdot.48-.02)<-.156$. On the unperturbed range $.062<\Delta(t)<.155$. The guard always accepts on G, and
$$
 |r-q|\le .03|z|/\Delta(t)
$$
by the signal slope bound and clipping. Here q is the true mixture weight.

**Radial decision.** Write $k=1+3p$ and $J(q)=j q(1-q)/(1+3q)$ with $j=2(1-C/4)^2$. At $s=s_r$ the A gap is bounded by $(1-p)/2+(s-m)^2/2+1.5(E-p)_+^2$. Indeed $ms\ge\min(p,E)$ from the endpoint lengths. The B gap is bounded by $C^2(1-p)/(8k)+k(s-Cm/k)^2/2$ by extending the hinge square. The continuum gap equals their true mixture minus $J(q)$. Completing the square in their radial penalties gives
$$
 \frac{(1-q)(s_r-m)^2+q k(s_r-Cm/k)^2}{2}
 = \frac{q(1-q)V(p)}{k(1+3pq)}
 +\frac{V(p)(r-q)^2}{(1+3pq)(1+3pr)^2},\qquad
 V(p)=p(C-k)^2/2.
$$
Charge the second term by the conditional mean upper bound $V(p)(.03/\Delta(t))^2(1-p)/65$.

**Fresh direction.** When $w<0$ necessarily $z<0$ by signal monotonicity, and $s_r=m$. The change in clean gap is at most
$$
 b^2/2 - \psi_q'(p)bz + 1.5 b^2 z^2 .
$$
The two nonnegative terms average at most $P=.018^2(1+3/128)/4$ by symmetry. For $q\ge.5$ there is no correction since $q\Delta(t)>.03$. For $q\le.011$, every $z\le-.087$ triggers it on G, since the signal slope is at least $.989$ and $.989(.02)(.087)>.011(.155)$. Also $\psi_q'(p)\ge.989$. The guaranteed mean benefit before charging P is at least
$$
 H=.018(.989)\left[\frac{4^{63}(1-.087^2)^{64}}{3.14160\binom{126}{63}\cdot127}-\Pr(G^c)\right].
$$
Integrate $-z$ over the negative spherical cap in 128 dimensions and round the exponent $63.5$ up. The sign-only rule avoids needing an accurate estimate of the last coordinate.

**Averaging.** Denote by $A_0$ the mean $(1-p)/2$ plus the expected retained A hinge penalty, by $B_0$ the mean full-square B baseline, by $T$ the integrated radial error bound and by $R$ the exceptional probability. Off G charge 1 for the mixture of endpoint starting gaps and retain the subtraction of $J(q)$. For $q\le h$ let
$$
 M_h=\mathbb E\left[\mathbf 1_G\frac{(1+3h)V(p)}{k(1+3ph)}\right].
$$
The integrand increases in h. The risk is at most
$$
 (1-q)A_0+qB_0+R+T
 -\frac{q(1-q)(j-M_h)}{1+3q}
 +P\mathbf1_{\{q<.5\}}-H\mathbf1_{\{q\le.011\}}.
$$

The checker bounds the density of p by the beta $(31,32)$ density times the beta normalizer ratio divided by two, using $\sqrt{p(1-p)}\le1/2$. It integrates upper envelopes on 2,000 m intervals with rational endpoint masses. For $B_0$ it uses the [geometric moment bound](../../noise.md). With upper bounds for all positive terms and a lower bound for H, use $h=.1,.5,1$ and split q at $.011,.1,.5$. On the first interval drop the negative radial term, then use the minimum $q(1-q)$ and maximum denominator on each of the next two. For $q\ge.5$ the radial subtraction covers $(1-q)(A_0-B_0)$ since $(j-M_1)/8>A_0-B_0$ for the certified upper endpoints. The four resulting upper bounds are $.253779,.253782,.253052,.253790$ rounded outward. The probability and loss calculations assume real arithmetic.
