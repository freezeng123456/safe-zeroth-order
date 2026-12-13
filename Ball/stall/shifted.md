# Two batches separate the spike families from fixed designs

Use $d=128$, $k=64$, $\delta=.02/\sqrt{128}$, $D=.00648$, $\gamma=\sqrt{2D}$ and the [full-class safety requirement](band.md). Consider the scored functions
$$
f(x)=a+\frac\beta2\|x\|^2-\phi(u^\top x),\qquad
\phi(t)=\gamma t+\frac{\alpha}{2}t^2,\qquad
\alpha=\beta-1,\quad \beta\in\{2.5,4\}.
$$
The unit vector $u$, choice of $\beta$, and offset $|a|\le\delta$ are unknown. The initial report is $y(0)=0$. The minimizer is $\gamma u$ and the starting gap is $D$. The rule uses the two candidate curvatures and the value of $\gamma$ to predict a direction. Safety holds on the entire class of 1-strongly convex, 4-smooth functions, including when these predictions fail.

For every fixed scored objective and any allowed causal errors, the same two-batch policy guarantees the following lower bounds on $\mathbb E[f(0)-f(X)]$. Subtract each from $D$ to bound the expected gap. The event column is a lower bound on the probability of the sufficient event in the proof.

| $\beta$ | Offset | Event probability | Expected decrease |
|---:|:---|---:|---:|
| 2.5 | zero | $2.39\cdot10^{-4}$ | $4.2\cdot10^{-8}$ |
| 4 | zero | $6.03\cdot10^{-7}$ | $4.9\cdot10^{-11}$ |
| 2.5 | any allowed | $1.10\cdot10^{-4}$ | $1.3\cdot10^{-8}$ |
| 4 | any allowed | $2.68\cdot10^{-7}$ | $1.8\cdot10^{-11}$ |

The [fixed lower bound](transverse.md) gives some $\beta=2.5$, $a=0$ instance with expected decrease below $1.464\cdot10^{-12}$ for every safe private fixed batch. Thus the proof separates the two designs on the $\beta=2.5$ family and on the union of both families, even with unknown offsets. That lower bound alone cannot separate designs on $\beta=4$ in isolation. The gain certified on the union is very small and says little about a typical run. The [rational checker](shifted_check.py) uses only the Python standard library.

The [linear variant](#unknown-transverse-curvature) below removes the two-candidate assumption. With the same budget and unknown offset it guarantees more than $2\cdot10^{-12}$ on the entire interval $1\le\beta\le4$, which also separates the designs.

## Policy

Draw a Haar orthonormal 60-frame. Its first axis is $w$. In the other 59 dimensions place a centered unit regular simplex $a_1,\ldots,a_{60}$ with column matrix $A$. Thus $A\mathbf1=0$ and $AA^\top=(60/59)P_\perp$, where $P_\perp$ projects onto those 59 dimensions. With $c=.9$ and $r=.43$, use the fixed first batch
$$
w,\quad -w,\quad x_i=cw+r a_i\quad(1\le i\le60).
$$
Each $x_i$ has squared norm $.9949$. Guess $\beta=4$ if $y(w)+y(-w)>3$, and $2.5$ otherwise. Use that guess in
$$
\widehat t(x)=\frac{\sqrt{\big[\gamma^2+2\alpha(\beta\|x\|^2/2-y(x))\big]_+}-\gamma}{\alpha},
\qquad
Z=\widehat t(w)w+\frac{59}{60r}\sum_i\widehat t(x_i)a_i .
$$
Let $v=Z/\|Z\|$, using $w$ if $Z=0$. The shift $cw$ increases the derivative of $\phi$ across the simplex when $u^\top w$ is moderately positive. The simplex eliminates the common shift after inversion.

Read $-hv,Hv$ together, with $(h,H)=(.036,.129)$ for the low guess or $(.046,.104)$ for the high guess. Set
$$
m=\left[\frac{y(-hv)-y(Hv)-2\delta-2h^2+H^2/2}{h+H}\right]_+,\qquad
X=\min\{1,m/2.1\}v.
$$
On the full class the two Taylor bounds imply $-\nabla f(0)^\top v\ge m$ whenever $m>0$. With step length $\ell$ the decrease is then at least $\ell(m-2\ell)>0$. When $m=0$ the rule returns zero. The same proof covers any pilot or mistaken guess.

## A favorable projection and its probability

Write $P=ww^\top+P_\perp$, $p=\|Pu\|^2$, $t=u^\top w$, $z_i=u^\top a_i$. Use the event
$$
p_0\le p\le .75,\qquad .21/\sqrt{p_0}\le t/\sqrt p\le .45,
\qquad \min_i z_i\ge-.32 .
$$
Take $p_0=.60,.71,.62,.72$ respectively in table order. In particular $t\ge .21$. The sum of the two axial reports differs from $\beta-\alpha t^2$ by at most $4\delta$. Since $t^2\le .75(.45)^2$, the guess is correct throughout the event.

By rotation invariance $p\sim\operatorname{Beta}(30,34)$, whose survival function is $\sum_{j=0}^{29}\binom{63}j p^j(1-p)^{63-j}$. Independently $t/\sqrt p$ has the first-coordinate law on the unit sphere in 60 dimensions, with density
$$
\frac{4^{29}(29!)^2}{\pi\,58!}(1-x^2)^{28.5}.
$$
For the event's positive interval the checker uses $\pi<22/7$, replaces the exponent by 29 and sums right endpoints on complete intervals of length $.001$.

Conditional on $p,t$, the remaining projection is uniform on a sphere of radius $\sqrt{p-t^2}\le\sqrt{.75}$ in 59 dimensions. A bad coordinate requires a normalized negative excursion beyond $b=.369<.32/\sqrt{.75}$. A union bound over the 60 vertices and integration of the density with an extra factor $x/b$ on $[b,1]$ give failure probability at most
$$
60\frac{58!}{4^{29}29!\,28!}\frac{(1-b^2)^{29}}{58b}<.122 .
$$
Multiplying the first two probabilities and this conditional success bound gives the event column. This calculation does not condition on any reported value.

## Inversion error

Use $g=.11384<\gamma$, $\bar\delta=.001768>\delta$, and $\eta=\bar\delta$ for zero offset or $2\bar\delta$ for unknown offset. Let
$$
S=\gamma+\alpha ct,\quad s=g+\alpha c(.21),\quad b_1=\alpha r,\quad
\kappa=.32 b_1/s,\quad C=\frac{3-2\kappa}{(1-\kappa)^2}.
$$
On the event the clean positive square root for $x_i$ is $S+b_1z_i\ge s-.32b_1>0$ and that for $w$ is at least $s$. The squared root argument changes by at most $2\alpha\eta$. Choose $\rho=.962,.961,.921,.919$ respectively in table order, so that
$$
(2\rho-1)^2<1-\frac{2\alpha\eta}{(s-.32b_1)^2}.
$$
Rationalizing the square-root difference bounds $|\widehat t(x)-u^\top x|$ by $\eta/(\rho\,(\gamma+\alpha u^\top x))$ at every inverted site.

For $x\ge-\kappa$ the exact identity $(1+x)^{-2}=1-2x+x^2(3+2x)/(1+x)^2$ gives the upper bound $1-2x+Cx^2$. Apply it with $x=b_1z_i/S$ and use $\sum z_i=0$, $\sum z_i^2=(60/59)(p-t^2)$. Without errors $Z=Pu$. Orthogonality and $\|(59/60)A\|_{\rm op}^2=59/60$ therefore yield
$$
\|Z-Pu\|^2\le E^2=
\left(\frac{\eta}{\rho s}\right)^2
\left[1+\frac{59+.75 C(b_1/s)^2}{r^2}\right].
$$
In all four rows $U=p_0-E^2>0$. Distance to the nonnegative ray through $Z$ is at most $E$, so $u^\top v\ge \sqrt U$.

## Why the asymmetric confirmation works

Write $q=\gamma u^\top v$ and $K=\beta-\alpha(u^\top v)^2$ for the true descent slope and directional curvature. Direct substitution for the two noisy reports gives
$$
m\ge q-\frac{(4-K)h^2+(K-1)H^2+8\delta}{2(h+H)}.
$$
For a given $K$ the penalty is minimized when $(4-K)h=(K-1)H=\sqrt{8\delta(4-K)(K-1)/3}$. The chosen radii are rounded near the onset of a positive guarantee. Since $H>h$, the bound increases with alignment on the event. Substitute $q_0=g\sqrt U$, $K_0=\beta-\alpha U$, and $\bar\delta$ to get a positive lower bound $m_0$ on $m$.

Here $K\le K_0\le2$ and $m\le q\le\gamma<1$. The quadratic decrease $q\ell-K\ell^2/2$ increases up to $q/K$, which covers the whole interval $[m_0/2.1,m/2.1]$. The decrease on the event is thus at least $m_0(q_0-m_0/2)/2.1$. Multiply by the event probability and use safety elsewhere to obtain the table.

**Three batches.** Read the two axial sites first, then orient $w$ toward the lower report before placing the simplex. The sign is correct whenever $|t|\ge .21$ because $\gamma|t|>\delta$. Either sign of the seed now works, doubling all four lower bounds with the same 64 calls.

## Unknown transverse curvature

Here $\beta$ can be anywhere in $[1,4]$. The axial curvature 1 and the gap $D$ are used through $\gamma$. The rule continues to allow an unknown offset in $[-\delta,\delta]$. To remove the need for a known transverse curvature, take $c=.975$, $r=.22$ and the same 62-site first batch. With $\Pi_I$ denoting clipping to $I$, set
$$
\widehat t=\Pi_{[-.5,.5]}\frac{y(-w)-y(w)}{2\gamma},\qquad
\widehat\alpha=\Pi_{[0,3]}\frac{y(w)+y(-w)-1}{1-\widehat t^2},
$$
$$
Z=(\gamma+c\widehat\alpha\widehat t)\widehat t\,w
   -\frac{59}{60r}\sum_i y(x_i)a_i.
$$
Normalize and confirm as before, always using $(h,H)=(.046,.104)$. The two confirmation sites still certify safety pathwise. The pilot uses linear combinations of the simplex values, avoiding individual inversion.

Take $.735\le p\le .765$ and $.21/\sqrt{.735}\le t/\sqrt p\le .45$, so $.21\le t\le .4$. For $S=\gamma+\alpha ct$ the goal is to estimate $SPu$. First $|\widehat t-t|\le\delta/\gamma<\epsilon=.016$. From the axial sum and clipping,
$$
\frac{|\widehat\alpha-\alpha|}{S}\le
\frac{\max\{4\bar\delta/g,\ \epsilon(.8+\epsilon)/(.21c)\}}
     {1-(.4+\epsilon)^2}=:B_1 .
$$
Indeed the unscaled numerator error is at most $4\bar\delta+\alpha\epsilon(.8+\epsilon)$, and $S\ge g+.21c\alpha$. Thus
$$
|Z^\top w/S-t|\le
\epsilon(2+\epsilon/.21)+c(.4+\epsilon)^2 B_1<.047 .
$$

For the transverse component, define $V=(59/60)\sum_i z_i^2 a_i$. Expansion of the quadratic and simplex centering give
$$
\|P_\perp(Z/S-u)\|\le
\frac{\sqrt{59}\bar\delta}{rS}+\frac{\alpha r}{2S}\|V\|.
$$
The offset cancels exactly. Conditional on $p,t$, put $R^2=p-t^2$. Spherical fourth moments give $\mathbb E z_i^4=3R^4/(59\cdot61)$. The matrix $(59/60)A^\top A$ subtracts the coordinate mean, and $(1/60)\sum z_i^2=R^2/59$ deterministically. Hence
$$
\mathbb E[\|V\|^2\mid p,t]=R^4(3/61-1/59).
$$
By Markov's inequality, with conditional probability at least $1-1/1.4^2$,
$$
\|V\|\le V_0=1.4(.765-.21^2)\sqrt{3/61-1/59}.
$$
Together with the two projection conditions, the probability exceeds $4.3\cdot10^{-8}$ by the same beta and spherical integrals as above. No report independence is needed.

For an interval $l\le\beta\le b$, the noise term is largest at the lower endpoint and the coefficient of $\|V\|$ is largest at the upper endpoint. On the event the squared alignment is at least
$$
U=.735-.047^2-
\left[\frac{\sqrt{59}\bar\delta}{r(g+.21c(l-1))}
+\frac{(b-1)rV_0}{2(g+.21c(b-1))}\right]^2,
$$
with positive alignment by the same ray argument. The checker covers $[1,4]$ by consecutive intervals with endpoints
$$
1,\ 1.1,\ 1.2,\ 1.3,\ 1.4,\ 1.5,\ 1.75,\ 2,\ 2.5,\ 3.2,\ 3.7,\ 4.
$$
It uses $K_0=b-(b-1)U$ and $q_0=g\sqrt U$ in the confirmation proof. Each interval gives $U>0$, $K_0\le2$, $m_0>0$ and expected decrease greater than $2\cdot10^{-12}$. These intervals are used only for the proof. The policy is identical throughout.

**Only a gap ceiling is needed for the risk bound.** Allow the actual linear coefficient to be $\gamma'=\sqrt{2\Delta}$ for any $0\le\Delta\le D$, keeping the policy tuned to $D$. Put $\xi=2\cdot10^{-12}$. For $\Delta\le D-\xi$, safety alone gives final gap at most $D-\xi$. Otherwise $\gamma'>g$, and the pilot reports can be viewed as observations of the nominal spike with error at most $\delta+2\xi/g<\bar\delta$ because all sites have norm at most one. The confirmation still uses actual report errors bounded by $\delta$ and has actual slope at least $g\sqrt U$ on the event. Thus the same expected gap ceiling $D-\xi$ holds over the enlarged family. The $\beta=2.5$ fixed-design obstruction remains in this family.
