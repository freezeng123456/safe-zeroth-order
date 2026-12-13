# Independent check of the one-reading guard

The [implementation](calibrate.py) protects the final output relative to zero in exact arithmetic. It does not protect the exploratory queries. The safe radius is sharp for the two scalar intervals alone. Treating the pilot and trial intervals as independent can discard information from the full transcript, including their shared error at zero.

## When does the guard leave the proposed step unchanged?

Write $r=\min(1,G/2)>0$, $e=E/r$, $D=2\delta/r^2$ and $s=\sqrt{6(e+D)}$. For **every feasible trial reading**, no shortening is needed when
$$
 e+D\le .1,\qquad s+D-e\le 1/2. \tag{1}
$$
For $r\le1/2$ this criterion is also necessary for such a uniform statement about the two intervals. Exact trial readings allow $e\le(5-\sqrt{24})/2=0.050510\ldots$. In particular a perfect pilot and exact reading imply no clipping, including on nonlinear rays. With the exact orthogonal pilot of length $10^{-6}$ at $d=128$, $E\le0.75\sqrt{63}\,10^{-6}$. A trial radius of at least $.000118$ suffices for (1). Outside this range the actual trial reading can still certify the full step.

## Pilot and scalar reduction

Let $V$ have orthonormal columns and $M=aI+(b-a)\mathbf1\mathbf1^\top/m$ be the symmetric frame transform. Each column of $VM$ has unit length since $a^2(1-1/m)+b^2/m=1$. For pilot length $h$, put
$$
 Z=M^{-1}(1.25h^2\mathbf1-Y)/h,\quad G=\|Z\|,\quad
 v=Z/G,\quad p=Vv,\quad w=M^{-1}v.
$$
Use the first basis vector for $v$ when $G=0$. Each Taylor remainder differs from $1.25h^2$ by at most $.75h^2$. The unknown $f(0)$ is common to all readings, with $|f(0)|\le\delta$. Thus $g=-p^\top\nabla f(0)$ obeys
$$
 |g-G|\le E=(.75h+\delta/h)\|w\|_1+(\delta/h)|\mathbf1^\top w|.
$$
Also $|g|\le4$ by smoothness and the unconstrained minimizer bound. These statements are pathwise for all allowed errors.

Write $F(t)=f(tp)-f(0)$, so $F'(0)=-g$ and $1\le F''\le4$ almost everywhere. The trial report $y$ yields $L=y-2\delta\le u=F(r)\le U=y+2\delta$. At $r>0$ the possible slopes under these scalar conditions are
$$
 [l,j]=[G-E,G+E]\cap[-4,4]\cap[r/2-U/r,2r-L/r].
$$
For fixed $g$ the greatest feasible $u$ is $u_g=\min(U,2r^2-gr)$. At $r=0$ the actual algorithm has $G=0$ and returns zero. The zero-radius fallback would not be sharp for arbitrary external inputs with $G>E$.

## Why the interval endpoint is exact

For $0<t<r$ and fixed $g,u$, maximize $F(t)$ by placing the excess curvature $F''-1$ as early as possible. In the integral for $F(r)$, each unit of weighted curvature at $z$ contributes $(t-z)_+/(r-z)$ times as much to $F(t)$, a nonincreasing ratio. Hence the maximizer has curvature 4 through
$$
 b=r-\sqrt{(2r^2-gr-u)/1.5}
$$
and 1 thereafter. Taking $u=u_g$ maximizes the envelope. At fixed $t$, its derivative in $g$ is $-t$ for $t\le b$ and $b(t-r)/(r-b)$ for $t>b$ on the $u=U$ branch. The latter follows by differentiating $-gt+t^2/2+3bt-1.5b^2$. Therefore $g=l$ is worst. The nonnegative endpoint where the envelope leaves zero is $\max(0,l/2)$ for $l\le2b$ and $l-3b+\sqrt{(l-3b)^2+3b^2}$ otherwise. Use this branch when $u_l>0$.

For $t>r$ maximize the derivative at $r$ by placing excess curvature last, because the ratio is now $1/(r-z)$. Continue at curvature 4. With $u=u_g$, the envelope is
$$
 u+P(t-r)+2(t-r)^2,\qquad P=-g+r+\sqrt{6(u+gr-r^2/2)}.
$$
Where $u=U$, $P$ increases with $g$ since the square root is at most $3r$. When $u=2r^2-gr$, both $u$ and $P$ decrease with $g$. Hence the joint maximizer is $g=\operatorname{clip}(2r-U/r,l,j)$ and has $u=u_l$. When $u_l\le0$, convexity protects $[0,r]$ and the right endpoint is $r+(-P+\sqrt{P^2-8u})/4$. Truncate at one.

For any longer permitted step $t$ a maximizing witness has $F(t)>0$. With $g\ge0$ this puts its minimum in $[0,t)$, and with $g<0$ continuing at curvature 4 to the left gives the minimum at $g/4$. Add $\|x-(p^\top x)p\|^2/2$ in the remaining directions. The resulting function meets the minimizer bound. Taking $f(0)=(y-u)/2$ reconciles the free and trial reports. The construction proves sharpness for the scalar information, without claiming to reproduce the individual pilots.

## Proof of (1)

Let $x$ be the proposed length divided by $r$, $A=G/r\ge2$, and $H(z)=F(rz)/r^2$. Then $x=\min(1/r,A/K)$, where $K$ clips $2(y/r^2+A)$ to $[1,4]$.

For $x\le1$, smoothness suffices if $2x\le A-e$. Otherwise $x>.95$ and $A<2.1$, hence $K\le A/x<4$. This implies $H(1)\le A/(2x)-A+D<0$ and convexity gives the claim.

For $x>1$ we have $A=2$, $x\le2$, and $H(1)\le-2+1/x+D$. Put $w=1/x-1/2$, $q=x-1$ and $z=g/r-2\le e$. The late-curvature bound gives
$$
 H'(1)\le -1-z+\sqrt{6(w+D+z)}\le -1-e+\sqrt{6w+s^2}.
$$
The second inequality follows by monotonicity since $w+D+e\le.6$. Set $\sigma=\max(s,.4)$. The quantity $B=-.5+D-e+\sigma$ is nonpositive by (1). Use $\sqrt{6w+s^2}\le\sigma+3w/\sigma$ in $H(x)\le H(1)+qH'(1)+2q^2$. Since $w=(1-q)/(2x)$,
$$
 H(x)-B\le (1-q)\left[\frac1{2x}+1+e-\sigma+\frac{3q}{2x\sigma}-2x\right]
 \le (1-q)\left[4.45-\frac{3.25}{x}-2x\right]\le0.
$$
The last bound follows from $2\sqrt{6.5}>4.45$.

For necessity let $r\le1/2$ and $y/r^2=-1.5$. The proposal is $2r$. If $e+D\le.1$ and (1) fails, take $g/r=2+e$ and let $H''$ equal 1 up to $1-s/3$ and 4 thereafter. Then $H(1)=-1.5+D$ and $H(2)=-.5+D-e+s>0$. If $e+D>.1$, first shrink both widths proportionally to total .1. The witness still lies in the original intervals and $H(2)\ge-.6+\sqrt{.6}>0$. These counterexamples apply to the interval relaxation. A specific pilot could impose extra restrictions.

## Implementation checks

[Targeted checks](line_audit.py) and [output](line_audit.log) use independent linear programs with cellwise constant curvatures. The eight chosen cases include both locations of the early root, a zero trial difference, all three outer slope choices, a zero step and unit clipping. On these partitions the exact witnesses are representable. Checks also cover a nonlinear objective, an optimal start, the tilted and orthogonal pilots, and paid calls. The mathematical guarantee assumes exact arithmetic. The floating-point feasibility tolerance and one-percent margin in the code do not constitute an interval arithmetic certificate.
