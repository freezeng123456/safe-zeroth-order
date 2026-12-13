# When one value can calibrate a safe quadratic step

Suppose $f(0)=0$, $f'(0)=-1$, the gradient is Lipschitz globally, and $1\le f''\le M$ almost everywhere. After seeing one exact $f(r)$ at a fixed site, the output must minimize every quadratic exactly and have value at most zero on every function in the class.

**Sharp threshold.** Such a site exists precisely for $1\le M\le M_*$, where $9<M_*<10$. The unique-root formula below gives $M_*\simeq9.97109$ and its unique site $r_*\simeq0.67919$. The threshold is unchanged if both query and output must lie in $[0,1]$. For the original $M=4$, a simpler rule uses $r=1/2$ and guarantees $f(x)\le-3x/32$ even for nonquadratics. The last section gives the scaling and clipping argument.

## Exact admissible interval

Every $r\ne0$ forces the decoder
$$
 K=2(f(r)+r)/r^2,\qquad x=1/K.
$$
Indeed $K\in[1,M]$ by integration, and the quadratic $-s+Ks^2/2$ yields exactly that reading. At $r=0$ exactness fails unless $M=1$. When $M\le2$ all nonzero sites work by $x\le1$ and $f(x)\le-x+Mx^2/2$. For $M>2$ any negative site fails by putting curvature 1 to the left and $M$ to the right, forcing $x=1$.

For $M>2$ put $B=\sqrt{M-1}$, $T=(M-2)/2$. Define
$$
 L_M(a)=\frac{B-\sqrt{1+2a^2}}{(1+a^2)(B-a)},\quad
 U_M(t)=\frac{B-\sqrt{B^2-1-2t}}{(1+t)(B-\sqrt{B^2-t})}.
$$
All positive sites, including sites beyond 1, work exactly when
$$
 \ell(M):=\max_{0\le a\le\sqrt T} L_M(a)\ \le\ r\ \le\ 
 u(M):=\min_{0<t\le T} U_M(t).
 \tag{1}
$$
The threshold $M_*$ is the unique solution $\ell(M)=u(M)$. Both extrema are unique and interior. In particular $\ell(M)<1$, so allowing sites beyond 1 cannot raise the threshold.

### Proof of (1)

Only $1\le K<M/2$ can cause an increase, by the smoothness bound. Write $t=K-1=a^2$. Conditional on the reading, the excess curvature $v=(f''-1)/(M-1)$ has $0\le v\le1$ and
$$
 \int_0^r (r-s)v(s)\,ds=r^2t/(2B^2).
$$
The target integral has kernel $(x-s)_+$. For $x\ge r$ the target-to-reading kernel ratio increases on $[0,r)$, so one maximizes by filling the right end first and setting $v=1$ beyond $r$. For $x\le r$ the ratio decreases, so fill the left end first. To see optimality, subtract the ratio at the switch times the reading kernel from the target kernel. The integral of the subtracted part is fixed, and each proposed choice sets $v=1$ on the positive part of the difference and $0$ on the negative part. Endpoint choices follow directly. Both extremizers extend globally by integrating a bounded piecewise constant curvature.

* For $r\le x$ the switch from 1 to $M$ in curvature occurs at $s_0=r(1-a/B)$. The worst value is $-x+x^2/2+B^2(x-s_0)^2/2$. Nonincrease is equivalent to $r\ge L_M(a)$.
* For $r\ge x$ the switch from $M$ to 1 occurs at $s_1=r(1-\sqrt{B^2-t}/B)$. The worst value is $-x+Mx^2/2-B^2(x-s_1)_+^2/2$. Nonincrease is equivalent to $r\le U_M(t)$ for $t>0$, and automatic at $t=0$.

Because $L_M(a)<x<U_M(t)$ wherever both are defined, the two conditions can be imposed simultaneously. The limiting upper constraint at $t=T$ is included by continuity from below. This proves (1) with actual counterexamples for every excluded site.

## Uniqueness and a rational bracket

Write $b=\sqrt{1+2a^2}$, $D=(1+a^2)(B-a)$. The derivative of $(B-b)/(B-a)$ has sign $B(b-2a)-1$, strictly decreasing from a positive value to a negative value. Its zero $a_0$ satisfies $3a_0<B$ since $\sqrt{1+2B^2/9}<2B/3+1/B$. Beyond $a_0$, $L_M$ decreases. Up to $a_0$ its derivative has numerator $S=-b'D-(B-b)D'$, with
$$
 S'=-b''D-(B-b)(2B-6a)<0.
$$
Thus exactly one maximum occurs, as $S(0)>0$ and $L'_M(a_0)<0$.

Rationalizing gives
$$
 U_M(t)=F(t)P(t),\quad F(t)=\frac{2+1/t}{1+t},\quad
 P(t)=\frac{B+\sqrt{B^2-t}}{B+\sqrt{B^2-1-2t}}.
$$
With $h(s)=1/[2\sqrt{B^2-s}(B+\sqrt{B^2-s})]$,
$$
 (\log U_M)'=-\frac1{t(1+2t)}-\frac1{1+t}-h(t)+2h(1+2t).
$$
This increases strictly from $-\infty$ to $+\infty$, since $h$ is increasing and convex by differentiation. These two derivative tests and (1) permit nested bisection without searching a grid.

Increasing $B$ strictly raises $L_M$ at each existing $a$ and lowers $U_M$ at each existing $t$. For the latter claim differentiate $\log P$ in $B$ to get $1/\sqrt{B^2-t}-1/\sqrt{B^2-1-2t}<0$ in the interior. The domains expand, so $\ell$ increases strictly and $u$ decreases strictly. The unique interior roots of the derivative tests vary continuously by their strict sign changes.

* At $M=9$, $r=2/3$ works. For the lower bound it suffices to consider $a\le a_0<1/\sqrt2$, where $b\ge1+2a^2/3$. Then
$$
 3(B-b)-2D\le 2\sqrt2-3+2a-(2+3\sqrt2)a^2<0
$$
since $2+3\sqrt2>3+2\sqrt2=1/(3-2\sqrt2)$. For the upper bound use decreasing $F$ and increasing $P$ on $(0,7/2]$. Up to $5/2$ one has $F\ge24/35$ and $P\ge1$. From $5/2$ to 3 one has $F\ge7/12$ and $P>6/5$. From 3 to $7/2$ one has $F\ge32/63$ and $P\ge (2\sqrt2+\sqrt5)/(2\sqrt2+1)>21/16$. All three products exceed $2/3$.
* At $M=10$, the two readings indexed by $a=1/8$ and $t=18/5$ already contradict one another. Direct substitution gives
$$
 L_{10}(1/8)>1016/1495>19/28>27800/40986>U_{10}(18/5),
$$
using $\sqrt{33/32}<65/64$, $\sqrt{4/5}>59/66$ and $\sqrt{27/5}<93/40$.

## Uniform decrease for the half-slope query

Set $M=4$, $r=1/2$. If $K\ge2$ then $x\le r$, so by convexity and smoothness
$$
 f(x)/x\le -1+\min\{K/4,2/K\}\le-1+1/\sqrt2.
$$
For $1\le K\le2$ put $s=K-1$, $z=\sqrt{s}(1-s)$. Expanding the right-end extremizer above gives
$$
 2+2f(x)/x\le 7/4+\sqrt3\,z/2+s\big(1-4/(1+s)+s/4\big)
 \le 7/4+\sqrt3\,z/2-3z^2\le29/16.
$$
The middle inequality follows by multiplying $1-4/(1+s)+s/4+3(1-s)^2$ by $4(1+s)$, giving $s(-7-11s+12s^2)\le0$. Hence $f(x)\le-3x/32$ in all cases.

For an original line $g$ with $g'(0)=-G<0$ and allowed distances $[0,R]$, normalize by $f(s)=(g(Gs)-g(0))/G^2$ and let $A=R/G>0$. Use site $q=\min(r,A)$, compute $K$ at $q$, and output distance $p=G\min(1/K,A)$. This is the constrained quadratic optimum. For any site from (1) safety survives clipping. If $q=r$, convexity preserves the decrease per unit distance upon shortening the step. If $q=A<r$, then $1/K\ge A$ gives $f(A)/A\le-1/2$, while $1/K<A$ only needs the upper constraint $q\le u(M)$. In the latter case with $M=4$, $r=1/2$, use the same convexity and smoothness argument with $Kq/2\le K/4$. Thus
$$
 g(p)-g(0)\le -3Gp/32
$$
for the clipped half-slope query as well. A zero slope requires no step. These claims assume an exact directional slope and reading. Estimated slopes and perturbed values need separate safeguards.

## A cost even with an exact slope

At $M=4$ the blind action $1/4$ guarantees $f(1/4)\le-1/8$, sharp on the curvature-4 quadratic. **Every measurable one-value rule exact on all quadratics incurs $\sup_f\mathbb E f(X)\ge -1/8+1/10000$**, even with private randomness and the function chosen before the tape. Thus exactness and safety leave a genuine worst-case cost relative to the blind action. This compares decrease from the origin on a single line. It does not by itself order objective gaps on a multidimensional family.

Take $p=\Pr(r>4/9)$. If $p\le1/6$, use curvature 1 up to $4/9$ and 4 thereafter. On $r\le4/9$ the transcript agrees with the curvature-1 quadratic, so $X=1$ almost surely and $f(X)=-1/27$. Elsewhere $f(X)\ge-1/2$ by strong convexity. The expectation is at least $-5/162-1/12>-1/8+1/10000$.

If $p>1/6$, consider curvature 4 up to $1/4$ and $b$ thereafter, with $b$ uniform in $[1,4/3]$ independent of the tape. Every such function has minimum $-1/8$ at $1/4$. On $r>4/9$ the matching quadratic has curvature
$$
 K=4-(4-b)(1-1/(4r))^2<4-(8/3)(7/16)^2<7/2.
$$
For almost every tape the decoder is correct on Lebesgue-almost every quadratic curvature by Fubini, since for each fixed curvature it is correct almost surely. At each of these sites the displayed $K$ is a nonconstant affine function of $b$. Hence the decoder gives $X=1/K>2/7$ almost surely on this event under the joint law. Strong convexity costs at least $(2/7-1/4)^2/2=1/1568$ above the minimum there. Averaging gives an excess greater than $1/9408$, so some fixed $b$ yields the claimed lower bound. Both examples remain valid with sites and answers restricted to $[0,1]$.
