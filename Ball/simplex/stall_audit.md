# Independent audit of the three-probe threshold

Let $0<\delta\le 1/6$ and $h=\sqrt{2\delta/3}$. Assume $f$ is differentiable, 1-strongly convex and 4-smooth on the line, with minimizer in $[-1,1]$. The supplied $y(0)=0$ has the same absolute error allowance $\delta$ as each paid reading. Assume the minimizer lies to the right **only for the progress guarantee**. Safety holds for every consistent function. Reflection handles the opposite prediction.

**Result.** Write $D=f(0)-\min f$. Three paid readings at $-h,2h,3h$ suffice for a safe output $x$ satisfying
$$
 f(0)-f(x)\ \ge\ \tfrac14(D-2\delta)_+
$$
when the prediction is correct. At $D=2\delta$ even the entire oracle can coincide with one from a stationary start. The threshold is sharp. The factor $1/4$ is a guarantee and its optimality is open here.

## Computable output and safety

Work in coordinates $z=x/h$, with $F(z)=f(hz)/h^2$, $Y(z)=y(hz)/h^2$ and radius $R=1/h\ge3$. The error bound becomes $3/2$. Let $r$ minimize $F$, $g=-F'(0)$, $\Delta=F(0)-F(r)$. Compute
$$
 T_b=Y(-1)-2-Y(b)+b^2/2-3,\qquad
 m=\max\{0,T_2/3,T_3/4\},\qquad
 s=m+\min\{m,\sqrt6\},\qquad x=h\min\{R,s/4\}.
$$
Smoothness on the left and strong convexity on the right give $T_b\le(1+b)g$. If $m=0$ the output stays at zero. Otherwise every consistent function has $g\ge m>0$ and $r>0$. Then $s\le2g$ and
$$
 F(0)-F(s/4)\ge \frac{g^2-(g-s)^2}{8}\ge0.
$$
In fact $m>0$ gives strict descent. Equality would require $s=2g$, thus $m=g$ and equality in $T_b\le(1+b)g$ for an active $b$. That requires $F(t)=F(0)-gt+t^2/2$ throughout $[0,b]$ by convexity of $F(t)-t^2/2$. Equality in the smoothness bound would require $F(t)=F(0)-gt+2t^2$ throughout $[0,s/4]$, which overlaps in a positive interval. Clipping preserves every decrease bound because $r\le R$.

## Lower bound on the observed certificate

Suppose $r>0$ and $\Delta>3$. Then $r\le g\le4r$. Reversing the curvature inequalities and charging both error differences gives
$$
 T_b\ge F(0)-F(b)+g-15/2+b^2/2
      \ge \Delta+g-15/2+b^2/2-2(b-r)^2.
$$

* If $r\le2$, integrate $-F'(t)\le\min\{g-t,4(r-t)\}$ from $0$ to $r$. This gives $3<\Delta\le2r^2-(4r-g)^2/6$. Hence $r>\sqrt{3/2}$ and
  $$
  g>4r-\sqrt{12r^2-18}\ge5/2+2(2-r)^2.
  $$
  For the last inequality $4r-5/2-2(2-r)^2$ is positive on this interval. Its square minus $12r^2-18$ equals $(r-3/2)^2(4r^2-36r+57)\ge0$. Thus $T_2\ge\Delta-3$.
* If $2\le r\le3$, then $g\ge r\ge2(3-r)^2$, so $T_3\ge\Delta-3$.
* If $r\ge3$, integrate $-F'(t)\ge r-t$ up to $3$. This gives $T_3\ge g+3r-15/2$.

## Why the larger step gives a linear decrease in excess gap

Set $A=\sqrt{g^2-2\Delta+6}$. Strong convexity gives $\Delta\le gr-r^2/2$, so $A\ge\sqrt{(g-r)^2+6}$ and $g>\sqrt6$. We already have $s\le g+\sqrt6\le g+A$. To prove $s\ge g-A$, check both terms of $s=\min\{2m,m+\sqrt6\}$.

* If $r\le3$, then $2m\ge(\Delta-3)/2\ge 2(\Delta-3)/(g+A)=g-A$. If $m\ge\sqrt6$, also $m+\sqrt6\ge2\sqrt6>r\ge g-A$. For smaller $m$ the first bound suffices.
* If $r\ge3$, then $m\ge(g+3r-15/2)/4\ge r-15/8$, hence $m+\sqrt6\ge r$. Also $g-2m\le(g-r)/2+3/4\le\sqrt{(g-r)^2+6}\le A$.

Thus $(g-s)^2\le A^2$ and the smoothness bound gives $(\Delta-3)/4$ before rescaling. This argument is pointwise in the errors.

## Indistinguishability at equality

Use the same normalized coordinates. Set $F(0)=3/4$, $F'(0)=-3$ and take curvature 1 to the left of 1 and 4 to the right. Then $r=3/2$ and $\Delta=3$. A second function $H$ has $H(0)=-3/4$, $H'(0)=0$ and curvature 4 on $(-1,0)$ and 1 on $(0,2)$. Match $F$'s curvature outside $[-1,2]$, joining values and derivatives continuously. Both belong to the class. The difference $F-H$ equals 3 on the left tail, decreases across $[-1,2]$ and equals $-3$ on the right tail. Therefore $Y=(F+H)/2$ has $Y(0)=0$ and error at most $3/2$ for both, at every site. The stationary function forces any safe policy to return zero, even with private randomness and any number of calls. Scaling back gives $D=3h^2=2\delta$.

The positive-noise assumption matters. For $\delta=0$ the three sites coincide and these formulas do not apply.

## Fixed errors also give sharp two-call success probability one half

Here the entire answer function is fixed before private randomness. Each repeated query returns the same value. Even if safety requires only nonincrease in expectation on stationary instances, the worst-case success probability with two adaptive readings at $\Delta>3$ is at most $1/2$. Picking $b$ uniformly from $\{2,3\}$ and using just $-1,b$ with $m=\max\{0,T_b/(1+b)\}$ attains this value. The case analysis above gives a correct pair for each objective, independently of errors. Its decrease is at least $(\Delta-3)_+/4$, so the randomized pair also guarantees expected decrease at least $(\Delta-3)_+/8$ when the sign prediction is right.

For the upper bound use $F,H,M=(F+H)/2,D=(F-H)/2,T,U,V,Q$ from [the two-call construction](two_stop.md#two-fixed-alternatives-force-failure-on-half-the-random-seeds), with its **modified tails** that make the two contacts unique. Here $D$ denotes the half-difference in that construction. For any integer $N\ge1$, take $\epsilon=1/(20000N)$ and set $A=F+\epsilon(1/2-T)$. For $j=1,\ldots,N$ put $z_j=2\epsilon j$. Use the $2N$ fixed objectives $A_j=A+z_j$ and $Q_j=Q+z_j$. Their gaps are $3+3\epsilon/2+\epsilon^2/8$ and $3.05045$. All initial readings are zero, including on repeats. The shifted initial values remain within the error allowance.

Use these fixed replies at nonzero sites.

| Site | $A_j$ reply | $Q_j$ reply |
|---|---|---|
| $x\in U$ | $M(x)+z_j+2\epsilon$ | $M(x)+z_j$ |
| $x\in V$ | $M(x)+z_j-2\epsilon$ | $M(x)+z_j$ |
| Elsewhere | $M(x)+z_j$ | $Q(x)+z_j$ |

The $Q_j$ replies are legal by the window bounds in the linked construction. On $U$ the $A_j$ error is $-D(x)+\epsilon(3/2+x)$, with $D$ positive and the correction in $[0.48,0.52]\epsilon$. On $V$ the error is $-D(x)+\epsilon(x-5/2)$, with opposite signs. Off both windows $|D|\le3/2-3/10000$ and the additional error is at most $4\epsilon$. These bounds also show that the $A_j$ oracle agrees off $V$ with an admissible oracle for $H+z_j+2\epsilon$, and off $U$ with one for $H+z_j-2\epsilon$. Extend either partial oracle by truthful replies on the missing window. Both windows of the $Q_j$ oracle agree with an admissible oracle for $H+z_j$. Again override the origin by zero.

Safety forces zero output almost surely on each of these finitely many stationary oracles. Outside a common null set of private seeds, success on $A_j$ therefore requires hitting both windows. Hitting both on $Q_j$ forces failure. Fix one remaining seed. Its first query is the same across all $2N$ instances. If the first query lies in $U$, the $A_j$ first reply equals the $Q_{j+1}$ first reply for $j<N$. The shared second query therefore forces failure on $Q_{j+1}$ whenever $A_j$ succeeds. The map $j\mapsto j+1$ loses only one endpoint. For a first query in $V$ use $j\mapsto j-1$ instead. Any other first query makes all $A_j$ fail.

Hence at most $N+1$ of the $2N$ instances succeed per seed. Averaging over seeds gives worst-case success probability at most $(N+1)/(2N)$. Letting $N$ grow proves the claimed bound. The vanishing perturbation matters. This proof addresses the strict promise $\Delta>3$ and leaves the success probability at a fixed positive margin open for fixed errors. The [reactive construction](two_stop.md) covers a fixed small margin.
