# Adjusting the first displacement after the pilot

This [two-batch rule](pilot_gain.py) estimates the size of the first gradient from its projection. It takes the second batch at one point, then uses a different coefficient on the first direction in the final answer. At half budget it gives a full-class upper bound of
$$
 \boxed{1.02981+2/d}
$$
for exact values when $d\ge128$ is divisible by four. Thus the limiting two-batch upper improves from the [previous 1.030947](../extrapolate.md). The many-batch upper is still smaller. The formula exceeds the fixed upper 1.04 at 128. As a comparison of certified upper bounds it first beats 1.04 at 200 among those dimensions. That does not imply an actual minimax crossover there.

## Algorithm

Use $p=1/4$ and take $pd$ orthogonal probes from zero in a private Haar frame, with projector $P$. Write $G=-\nabla f(0)/4$ and $Y=PG$. Form
$$
 z=\alpha Y,\quad \beta=1.404-.321\|Y\|^2/p,\qquad
 \alpha=1.141,\quad c=1.156.
$$
If $\|z\|>.99$, return zero and pad the budget. Otherwise spend $pd$ readings at the anchor $z$ and along $pd-1$ fresh orthogonal directions starting at $z$, with added projector $Q\subset I-P$ uniform in its complement. Return the projection to radius .99 of
$$ X=\beta Y-c\,Q\nabla f(z)/4 .$$
The $c$ in this note is a step coefficient. Noise is zero. The first steps and fresh gradients describe limits of forward differences. A finite legal implementation is given below.

## Interpolation with separate weights

Put $u=\arg\min f,\ q=u-G,\ H(x)=\|x-u\|^2-(f(x)-f(u))/2,\ R(x)=-\nabla H(x)/2$. Let $a=4/3$. Then $R(0)=q$ and $H(x)\ge H(y)-2R(y)^\top(x-y)+a\|R(x)-R(y)\|^2$ by smooth convex interpolation. Write $R=R(z)$ below. For $T=.086,\ U=.310,\ K=.1454$, put $s=(1-K)T,\ D=aK(2-K),\ h=aK(U+s)$. Use three lower bounds on $H(X)$, the tangents with gradient-square terms from $u,0,z$ with weights $1-K-s,s,K$. At $z$ use the two analogous bounds from $u,0$ with weights $1-U,U$. At zero use the bound from $u$. Completing the final gradient square and dropping its nonnegative remainder gives
$$
 \frac{f(X)-f(u)}2\le
 \|u\|^2-a(2s+2KU-s^2)\|q\|^2
 +\|X\|^2-2X^\top(u-sq-KR)
 +2Kz^\top(Uq-R)-D\|R\|^2+2h q^\top R.
 \tag{1}
$$
This holds for any output and anchor, even outside the ball. Analyze the displayed unprojected $X=\beta Y+cQ(u-R)$ first. The final projection and pilot stop are handled at the end.

The new ingredient is to condition on **only $PG$**. The fixed function knows the anchor through this vector. In particular $R(z)$ cannot encode which other directions were included in $P$ at the same observed vector. Put $g=\|G\|$, $e=G/g$ for $g>0$, $x=e^\top q$, $y^2=\|q\|^2-x^2$. At $g=0$ the ideal rule stays at the minimizer. With $w=1/4-1/d,\ r=w/(1-p)$ set
$$
 L=rc(c-2K),\qquad l=rc(1+K-c),\qquad j=l-rcs .
$$
After averaging over $Q$ the part involving $R$ is
$$
 -R^\top[D I-L(I-P)]R
 +2R^\top\{h q+K(\beta-\alpha) PG+(I-P)(lG+j q)\}.
$$
Conditional on $Pe$, $P$ has eigenvalue one on $Pe$, zero on $(I-P)e$, and on the remaining $d-2$ directions its mean is $\pi I$, $\pi=(pd-1)/(d-2)$, by rotational invariance. Replace $P$ in this expression by its conditional mean before maximizing over $R$. As $D>L$ this is three ordinary completed squares.

## Exact moments

Let $S=\|Pe\|^2\sim\mathrm{Beta}(pd/2,(1-p)d/2)$. Relative to the density multiplied by $S/p$, the mean and variance of $\beta$ are
$$
 b=1.404-.321g^2\frac{pd+2}{p(d+2)},\quad
 v=.321^2g^4\frac{2(pd+2)d(1-p)}{p^2(d+2)^2(d+4)} .
$$
Given $S$, the component of $q-xe$ in the plane spanned by $Pe,e$ has mean zero and mean squared length $y^2/(d-1)$ by rotation around $e$. Its squared fractions along the normalized $Pe,(I-P)e$ are $1-S,S$ respectively. Thus the three squares and the remaining terms in (1) give the following expected half-gap bound, writing $N=(g+x)^2+y^2$.
$$
\begin{aligned}
 J={}&N-a(2s+2KU-s^2)(x^2+y^2)\\
 &+p[(b^2+v)g^2-2bg(g+(1-s)x)+2KU\alpha gx]\\
 &+w[(c^2-2c)N+2cs((g+x)x+y^2)]\\
 &+p\frac{[hx+K(b-\alpha)g]^2+K^2vg^2}{D}
 +(1-p)\frac{[(h+j)x+lg]^2}{D-L}\\
 &+\frac{y^2}{d-1}\left[(1-p)\frac{h^2}{D}
     +p\frac{(h+j)^2}{D-L}
     +(d-2)\frac{[h+(1-\pi)j]^2}{D-L(1-\pi)}\right].
\end{aligned}
$$
The last denominator is where averaging over unknown pilot directions helps. Completing the square separately on each fully observed frame would allow the anchor gradient to depend on extra information.

## Uniform verification

The sector inequality $q^\top u\ge4\|q\|^2/3$ follows by adding the two interpolation bounds between zero and $u$. Consequently $0\le g\le1,\ x\ge0$ and
$$0\le y^2\le \min\{1-(x+g)^2,\,3gx-x^2\}.$$
The coefficient of $y^2$ in $J$ is positive since $1-1/4-a(2T+2KU)>0$. The coefficient of $x^2$ is at least that of $y^2$. Indeed the function $(h+t j)^2/(D-tL)$ is convex in $t$ on $[0,1]$, and the arguments $0,1,1-\pi$ in the last line with the indicated normalized weights average to $1-p$. Therefore after replacing $y^2$ by its upper bound the result is convex in $x$ on each piece. It suffices to check
$$
 x=0,\quad x=3g\ (g\le1/4),\quad
 x=1-g\ (g\ge1/4),\quad
 x=(1-g^2)/(5g)\ (g\ge1/4).
$$
The first three cases have $y=0$. At the last use $y^2=3gx-x^2$.

The [rational certificate](pilot_gain.py) proves $2J\le1.029809+2/d$ simultaneously for these arcs. Put $z_0=1/d\in[0,1/128]$. Multiply the difference by
$$
 (1+2z_0)^2(1+4z_0)(D-L)(1-z_0)
 [(1-2z_0)D-(1-p-z_0)L]
$$
and also by $g^2$ on the last arc. All factors are positive. Substitution gives degrees at most eight in each variable. In particular the variance uses the first two factors and the term with $\pi$ uses the last two. The remaining terms have at most one further degree in $z_0$ beyond the degree-seven common denominator. Exact interpolation at nine nodes per axis thus recovers every coefficient. The checker changes to the Bernstein basis and halves the $g$ intervals until all coefficients are nonnegative. Its four maximum subdivision depths are 0, 0, 3 and 6.

## Feasible finite readings

On $\|z\|\le.99$ the vector $u-sq-KR$ in (1) is a convex combination of $u,G,z-\nabla f(z)/4$ with total weight $s+K<.28$ on the latter two. The [projection proof](cap.md) bounds the expected increase in the right side of (1) due to clipping, in objective units, by $8\cdot10^{-13}$. For an actual implementation take forward radius $\eta=10^{-9}/\sqrt d$ at both anchors. The first estimate differs from $Y$ by at most $10^{-9}/4$ by Taylor. If the implemented pilot stops or the ideal pilot exceeds .99 then $S>.75$, since $1.141\sqrt{.75}<.99-10^{-8}$. The beta upper tail is at most $\exp[-d(.75-.25)^2]\le e^{-32}$ by the chi-square ratio bound. On this union charge at most 8, dropping the nonnegative right side of (1) for the unprojected action there. For this analysis draw both projectors on every path. Elsewhere the fresh projected gradient estimate differs from its ideal counterpart by at most $(1+\alpha)10^{-9}/4$, including the shift of its anchor. On the ball of radius $1+10^{-9}$ the map $Y\mapsto(1.404-1.284\|Y\|^2)Y$ has Lipschitz constant below 3 by its radial and orthogonal derivatives. The final projection is nonexpansive and the objective is 8-Lipschitz there on the unit ball. Hence the additional loss is below $2\cdot10^{-8}$. Together the three charges fit within $10^{-6}$, proving the claim. The algorithm is a mathematical real-arithmetic prescription. Cancellation can dominate at these tiny finite radii in floating point.
