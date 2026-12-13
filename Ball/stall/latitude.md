# How much alignment makes two probes decisive?

Take an unrestricted 1-strongly convex, 4-smooth objective with minimizer $x_*=r e$, $\|e\|=1$, $r>0$, and gap $\Delta=f(0)-f(x_*)$. This calculation separates **finding a direction** from **certifying it**. It does not assume an optimizer has access to $e$ or $r$.

For an oriented unit direction $v$ and sites $-Av,Bv$ define the clean contrast
$$
 T_f(v;A,B)=f(-Av)-f(Bv)-2A^2+B^2/2 .
$$
If it exceeds $4\delta$, the reported value difference minus $2\delta+2A^2-B^2/2$ is positive under every permitted error pair. Dividing by $A+B$ gives a certified lower bound on $-\nabla f(0)^\top v$. Moving a quarter of that bound gives safe strict improvement. This rule uses no assumption about the quality of the proposed direction or radii for protection.

Fix $p\in(0,1)$, let $w$ be any unit vector perpendicular to $e$, and write $v_\pm=\sqrt p\,e\pm\sqrt{1-p}\,w$. Consider the largest universal lower bound on the **average** of the two clean contrasts divided by $\Delta$, when $A=a r/\sqrt p$ and $B=b r/\sqrt p$ are chosen in advance at that latitude. For the upper endpoints below even optimizing the lengths separately after learning the whole axisymmetric function cannot improve the bound. Lengths are unrestricted in this auxiliary problem. At the gap of interest below all displayed tests fit in the unit ball.

| Squared cosine $p$ | $a$ | $b$ | Lower bound | Upper bound |
|---:|---:|---:|---:|---:|
| .5 | .2531792906 | .3723938147 | .62557311 | .62557312 |
| .7052 | .2903251131 | .8008597543 | 1.09118487 | 1.09118488 |
| .7055 | .2903401233 | .8018618196 | 1.09220195 | 1.09220196 |
| .75 | .2950015395 | .9639822582 | 1.25898381 | 1.25898382 |

[Rational checks](latitude_check.py) · [Log](latitude_check.log) · [Numerical search](axis_solve.py). The search is unnecessary for verification.

## Interpretation at 128 dimensions

With $\Delta=.00648$ and $\delta=.02/\sqrt{128}$ the critical contrast ratio is $4\delta/\Delta$.

- At $p=.7055$ one of the two reflected directions has clean margin above $4\delta$ by at least $.0000063$. A direction uniformly distributed at this latitude therefore passes with probability at least one half. The radius satisfies $r\le\sqrt{2\Delta}$, so both sites are feasible.
- At $p=.7052$ there is a single nonlinear function on which even the **entire** restriction to a subspace with this much squared projection of $e$ admits an indistinguishable stationary alternative. One fixed field works for every subspace of dimension at most 64 at or below this threshold. It uses the allowed uncertainty in the starting offset.
- At $p=.5$ even the optimal guarantee for this contrast is below $.626\Delta$. A typical half-dimensional projection of the minimizer direction need not make safe progress possible. More accurate estimation inside the same subspace may still fail.

These are conditional results. An oracle that provided a trustworthy distance and direction to the minimizer would change the information model. An ordinary solver can propose its own direction and scale and keep the certificate. The conditional success guarantee then depends on proposal quality.

## A lower certificate from four sites

Translate and rescale to $r=1$, dividing objective values by $r^2$. Set $f(e)=0$ and use coordinates with $e=(1,0)$ and transverse coordinate along $w$. Average the restriction of $f$ over reflection of the transverse coordinate. This preserves the curvature conditions, the minimizer and the starting gap. The contrast of the averaged function equals the desired average. Use the same letter $f$ for this symmetric function.

Let $F(z)=f(z)-\|z-e\|^2/2$. It is convex and 3-smooth with $F(e)=0$ and $\nabla F(e)=0$. Write $E=F(0)=\Delta-1/2$ in the new units. For $h=\sqrt{(1-p)/p}$ put
$$
 X=(-a,ha),\qquad Y=(b,hb).
$$
The reflection allows the negative site to have positive transverse coordinate. Let $Q,P,Z$ denote gradients of $F$ at $X,Y,0$. The second component of $Z$ vanishes by symmetry. The contrast is
$$
 a+b-\frac{3a^2}{2p}+F(X)-F(Y).
$$

For convex 3-smooth $F$ one has
$$
 F(i)-F(j)\ge \nabla F(j)^\top(i-j)+\|\nabla F(i)-\nabla F(j)\|^2/6 .
$$
Apply the descent lemma to $F$ minus its affine tangent at $j$, which has minimum zero. For a proposed ratio $W$, take $0<t<1$, $m=1-t$ and $W\ge m$. Sum this inequality for the following ordered pairs with the indicated weights.

| Pair | Weight |
|---|---:|
| $(X,Y)$ | $t$ |
| $(X,0)$ | $m$ |
| $(e,Y)$ | $m$ |
| $(e,0)$ | $W-m$ |

The left side equals $F(X)-F(Y)-WE$. On the right minimize over $Q$, which gives $Q=tP+mZ$. The remaining expression is
$$
 (me+tX-Y)^\top P + (mX+(W-m)e)^\top Z
 +\frac16[(1-t^2)\|P\|^2-2tm P^\top Z+(W-m^2)\|Z\|^2].
$$
Put $U=1-t^2$, $V=W-m^2$, $C=-tm$, $l_1=m-ta-b$, $l_2=W-m-ma$. When $UV>C^2$ minimizing over the remaining variables gives $-3L/2$ for
$$
 L=\frac{V l_1^2+U l_2^2-2C l_1 l_2}{UV-C^2}
  +\frac{1-p}{p}\frac{(ta-b)^2}{U}.
$$
Each lower bound in the table follows by verifying $a+b-3a^2/(2p)-3L/2-W/2>0$ with rational data.

## A nonlinear upper witness

In any dimension decompose $z=z_1e+z_\perp$. For $s\in(0,3)$, $0<c<1$ set $\kappa=ch$ and use the closed convex set
$$
 \mathcal C=\{P:P_1\ge-s+\kappa\|P_\perp\|\}.
$$
Take
$$
 F(z)=\sup_{P\in\mathcal C}\{P^\top(z-e)-\|P\|^2/6\},\qquad
 f(z)=F(z)+\|z-e\|^2/2 .
$$
The maximizing $P$ is the Euclidean projection of $3(z-e)$ onto $\mathcal C$. Thus $F$ is convex and 3-smooth, $F(e)=0$, $\nabla F(e)=0$ and $F(0)=s-s^2/6$. The function is admissible with $\Delta=1/2+s-s^2/6$. It can be rescaled to any smaller positive gap by a homothety.

Consider an arbitrary subspace with $\|\Pi e\|^2=p$, writing $\Pi$ for its projector. Define
$$
 A_0=\sup_{z\in\operatorname{ran}\Pi}\{f(z)-f(0)-2\|z\|^2\},\qquad
 B_0=\sup_{z\in\operatorname{ran}\Pi}\{\|z\|^2/2-f(z)+f(0)\}.
$$
Both maximands are concave and invariant under reflection about the projection axis within the subspace. Averaging reflected points shows it suffices to optimize on this axis. Parameterize by $z_1=u$ and $\|z_\perp\|=h|u|$. On the negative half-axis the projection is on the boundary of $\mathcal C$, since the unconstrained first coordinate is $\le-3<-s$. On the positive half-axis restricting to the boundary gives a lower bound for $F$. Consequently
$$
 f(z)-f(0)\ \ge\ \frac{u^2}{2p}-(1+s)u+
 \frac J2 (|u|+cu-v)_+^2,\qquad
 J=\frac{3h^2}{1+c^2h^2},\quad v=c(1-s/3),
$$
with equality for $u\le0$. This follows by optimizing the boundary expression over $\|P_\perp\|\ge0$.

The sign of the derivative at zero places the $A_0$ maximum on the negative half-axis and the $B_0$ maximum on the positive half-axis. With $u_*=(1+s-J(1-c)v)/(3/p-J(1-c)^2)$ satisfying $(1-c)u_*>v$ in the checks,
$$
 A_0=(1+s)u_*-\frac{3u_*^2}{2p}+\frac J2((1-c)u_*-v)^2,
 \qquad B_0\le\frac{(1+s)v}{1+c}+\frac{(1+s)^2}{2J(1+c)^2}.
$$
The sum bounds any contrast from sites in this subspace. The upper endpoints in the table follow by dividing by $\Delta$.

## A single hard field for adaptive subspaces

Use $p_0=.7052$, the witness for that row, and scale it to $D=.00648$. Put the minimizer along a fixed $e$ and initially normalize the value at zero to zero. In a reference copy of a subspace with squared projection $p_0$, the restricted function is a function of $\|x\|$ and the first coordinate $x_1=e^\top x/\sqrt{p_0}$. Use a reference dimension $k+1$. The [stationary approximation theorem](fit.md) gives a normalized stationary function $G$ within $[-A_0,B_0]$ of the restriction, now with the constants in original units. By averaging over the rotations fixing the first coordinate we can make $G$ depend only on $\|x\|$ and $x_1$. The computed upper bound satisfies $A_0+B_0<4\delta$.

Shift the scored function by $(B_0-A_0)/4$ and the stationary approximation by the opposite constant. Both offsets have magnitude less than $\delta$. At any nonzero point with $|e^\top x|\le\sqrt{p_0}\|x\|$, report the midpoint using those two invariants. Elsewhere report the exact shifted scored value. At zero report zero. This is one admissible field determined before the private draw.

For every subspace $S$ of dimension at most $k$ with $\|\Pi_S e\|^2\le p_0$, there is a linear isometric embedding into the reference space with first coordinate $e^\top x/\sqrt{p_0}$. Indeed the squared norm left to realize equals $\|x\|^2-(e^\top x)^2/p_0$, a positive semidefinite form of rank at most $k$. Pull back $G$ and add $\|x_{S^\perp}\|^2/2$ off the subspace, retaining the stationary shift. The resulting global stationary function fits all reports in $S$ with strict slack. Require expected safety for every stationary objective with any admissible offset and error field, with 64 paid values in 128 dimensions. For this requirement use a countable dense family of stationary representatives restricted to the unit ball and clip the field as in the [span proof](span.md). With a uniform hidden direction the same adaptive exposure argument gives
$$
 \Pr(\text{nonzero output})\le
 \Pr\{\operatorname{Beta}(32,32)>.7052\}<.00032
$$
averaged over orientations and tapes. This is a bound on possible movement even under full adaptation. It does not require the optimizer to remain in its queried span.

