# A simplex can miss the angle and still improve

One objective and one causal error field were fixed for all common radii of a 62-point Haar regular simplex. In **40,000** fresh draws the numerical interval test excluded cosine ≥ .60 at every radius in (0,1] for every draw. Under independent ideal sampling, a probability of at least .00043 would produce zero hits with probability at most $0.99957^{40000}=3.377\times10^{-8}$. The one-sided 99.9999% binomial upper limit is .00034533. These are computational findings with ordinary floating-point arithmetic. They cover only the normalized negative weighted sum proposal and assume a Haar simplex. A radius chosen privately or as a function of that simplex is covered by the same simultaneous check.

At radius .16 the secondary calculation with adverse final errors moved 9,509 times and never increased the objective. Mean improvement was $9.3947\times10^{-5}$ (standard error $1.1850\times10^{-6}$), or about .3624% of the gap. The median and bottom 5% gains were zero. A [separate proof](gain.md) now certifies expected improvement under all admissible errors on this family and on the scored cone. The full score class remains open.

[Protocol](protocol.md) · [Code](verify.py) · [Run](verify.log) · [Frozen hashes](protocol.sha256)

## Fixed teacher and mechanism

Use $s=\sqrt{2D}$, $b=1/4$, $a=\sqrt{1-b^2}$, and write $x=(t,z,w)$ with dimensions $1,111,16$. Set
$$
 C=\{(t,z):a\|z\|+b(t-s)\le0\},\qquad
 f(x)=\tfrac12\|x\|^2-st+\tfrac32\operatorname{dist}^2((t,z),C).
$$
Half squared distance to a closed convex set has 1-Lipschitz gradient and is convex. Composition with the coordinate projection preserves both properties. Thus $f$ is 1-strongly convex and 4-smooth. The origin and $s e_1$ lie in the flat part of the penalty, so $f(0)=0$, $x_*=s e_1$, $f_*=-D$, and $-\nabla f(0)=s e_1$. The requested mixture is exactly $s e_1$.

For direction $u$, write $t=u_1$, $h=a\|u_z\|+bt$, $k=at-b\|u_z\|$. In the plane with coordinates $(r\|u_z\|,rt-s)$, the nearest cone point is interior, on its side, or at the vertex. Correspondingly the squared distance equals
$$
 [rh-bs]_+^2+[rk-as]_+^2.
$$
The first term attenuates the linear trend of the readings in $t$. The ignored 16 coordinates also cause angular variation in the penalty. With $\sigma=.02/\sqrt{128}$ choose
$$
 \epsilon(ru)=\sigma\operatorname{sign}\bigl((.04-.16s)t+
 \tfrac32[.16h-bs]_+^2-\tfrac32(.16a\sqrt{111/128}-bs)^2\bigr).
$$
This amplifies the residual relative to a fixed linear reference at radius .16, even at other radii. It needs only the current direction. Use exact zero at the origin and terminal errors described below.

## Simultaneous interval check

Write $t,h,k$ as vectors across the simplex vertices $u_i$, $P$ for centering, and $Y_i(r)=f(ru_i)-r^2/2+\epsilon(ru_i)$, extending the right side continuously to $r=0$ for this calculation. The vertex Gram matrix equals $(62/61)P$. If the normalized proposal $v\propto-\sum_iY_i u_i$ has cosine ≥ .60 then
$$
 -t^\top Y(r)-K\|PY(r)\|\ge0,\quad K=.60\sqrt{62/61}.
$$
This condition includes a possible zero proposal. For an interval $[l,u]$ with midpoint $m$ and half-width $\eta$, fix $w=-t-K PY(m)/\|PY(m)\|$, using zero for a zero normalized vector. Cauchy–Schwarz bounds the left-hand side above by $F(r)=w^\top Y(r)$. For each coordinate set $r_i=u$ if $w_i>0$, else $r_i=l$. A hinge with positive threshold is active only for a positive slope and then stays active. Thus $F''/2$ is bounded above almost everywhere by
$$
 B=\tfrac32\sum_i w_i\bigl(h_i^2\mathbf{1}_{r_i h_i\ge bs}+k_i^2\mathbf{1}_{r_i k_i\ge as}\bigr).
$$
The derivative is absolutely continuous. An interval is excluded if
$F(m)+\eta|F'(m)|+\eta^2[B]_+<-10^{-10}$.
Otherwise bisect up to the depth limit and conservatively count any unresolved draw. This interval argument is analytic. The recorded computation uses float64 without directed rounding.

## Why the ray can still work

For $g=s/1.0001$, $A=.2$, $B=.3125$, let $\phi$ denote the cone penalty. Both the negative site and all possible output points are in the flat region since $Ag<bs$. On this instance the worst signs are $(-\sigma,+\sigma)$ at the negative and positive sites. The step is positive precisely when
$$
 sg(A+B)v_1 > \tfrac32 A^2g^2 +4\sigma+\phi(Bgv).
$$
The constant part alone requires only $v_1$ above about .383. With these errors, a positive output length is at most $s v_1/2$, so the gain $s v_1 L-L^2/2$ increases with length $L$. More generally even at the most favorable signs the same length bound holds. Thus minimizing the statistic really minimizes the gain here.

Run the script with Python 3.12 and NumPy 2.3.5 using the working directory containing this file. The log records all summary statistics.
