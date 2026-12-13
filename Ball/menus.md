# Sharp gain from limited feedback under every-run safety

[Model](README.md) · [Every-run safety](safety.md) · [Gaussian chord estimate](chords.md) · [Centered gradient estimate](bounds.md)

Use the same value oracle, with $\delta=c/\sqrt d$ and $a=d\delta$. Set $k=\lfloor d/2\rfloor$ unless specified. A method is safe if $f(X)\le f(0)$ on every run. Fix the entire private random tape, including coins that will only be drawn later. Allow at most $M=2^B$ different **ordered lists of query sites** as the replies vary, with $B$ a nonnegative integer. The lists include the initial zero and at most $k$ further sites. Stopping early is allowed. The output may use all real-valued answers and need not be queried. Thus $B$ limits how much feedback controls the sites. It places no limit on the precision of the final decision.

Write $S(d,c;B)$ for the minimax worst expected gap under these rules and $G(d,c;B)=2-S(d,c;B)$ for improvement over returning zero in the worst case. All logarithms are natural. There are absolute $C,\kappa>0$ such that, for $k\le d$,
$$
 G(d,c;B)\le C\min\left\{1,\ \frac Bd+e^{-\kappa a},\ 2^B e^{-\kappa a}\right\}. \tag{1}
$$
In particular $B\le c_0 a$ for a sufficiently small absolute $c_0$ gives only exponentially small improvement in $a$. For $1\ll a\ll d$ the [safe batch](safety.md) already gives $e^{-O(a)}$ at half budget.

For $k/d\to s\in(0,1]$, $c\to0$ and $1\ll a\ll B\ll d$, put $t^2=2B\log(2)/d$. Then
$$
 G(d,c;B)\ \ge\ [2(1+\sqrt s)-o(1)]t^2. \tag{2}
$$
If also $\log(d/B)\ll a$, equality holds to leading order. In particular at half budget,
$$
 \boxed{G(d,c;B)\sim 4\log(2)(1+1/\sqrt2)\,B/d.} \tag{3}
$$
The factor $1+\sqrt s$ comes from spending the certified decrease at the last site on a further move in an estimated descent direction. The scale restriction matters. With $a=\log\log d$ and $B=\lceil(\log d)^2\rceil$, the safe batch alone beats every constant multiple of $B/d$.

## 1. A safe construction using one adaptive site

Use $m=k-1$ Haar orthonormal directions, the columns of $Q$, with radius $h=\sqrt c$ for large $d$. Let $C_m=I-\mathbf 1\mathbf 1^\top/m$ and let $P=QC_m Q^\top$, a Haar projector of rank $n=k-2$. Write $g=-\nabla f(0)/4$. For the vector $Y$ of these $m$ reports define
$$
 \widehat g=-QC_mY/(4h),\qquad q=\widehat g/\|\widehat g\|.
$$
If the estimate vanishes use any unit vector in the range of $P$. The [centered estimate](bounds.md) gives $\mathbb E\|\widehat g-Pg\|^2=O(c)$ uniformly, including causal errors.

Privately draw $M$ independent uniform unit vectors in this range **after** the first $m$ replies. Choose $p$ maximizing $q^\top p$. Query $z=tp$ and use the report to define
$$
 \ell=\min\{2t^2,(-Y(z)-2\delta)_+\}.
$$
If $\ell=0$, return zero. Otherwise return
$$
 X=z+\lambda q,\qquad \lambda=\ell/[4(1+t+\ell)] . \tag{4}
$$
For large $d$, $t+\lambda\le1$. The validation certifies $f(0)-f(z)\ge\ell$ when $\ell>0$. Along the added segment the gradient norm is at most $4(1+t+\ell)$ by smoothness and the unit minimizer bound. Thus (4) is safe on every run. Fixing the random tape leaves at most $M$ choices for the final site, even though $q$ is real-valued. Drawing the vectors in advance but keeping them private gives the same law.

It suffices to consider sequences of objectives with initial gap $F=2-o(1)$, since the improvement in worst gap on any objective equals $2-F+\mathbb E[f(0)-f(X)]$. The [gradient inequality](bounds.md) then gives $\|g\|=1-o(1)$, whence $g^\top q=\sqrt s+o_{\mathbb P}(1)$ by Haar projection and consistency. Conditional on the exploratory history and frame, the maximum satisfies
$$
 q^\top p=(1+o_{\mathbb P}(1))\sqrt{2\log M/n}.
$$
Indeed, for $r=o(1)$ with $nr^2\to\infty$, the logarithm of a spherical cap probability is $-(1+o(1))nr^2/2$. Integrate the density proportional to $(1-x^2)^{(n-3)/2}$ from $r$ to $r+1/(nr)$ for a lower bound and use its Gaussian upper bound for the upper tail. Apply this at $1\pm\epsilon$ times the displayed scale for each fixed $\epsilon>0$. The component perpendicular to $q$ has uniform direction conditional on the maximum, so its dot product with $g$ is $O_{\mathbb P}(n^{-1/2})=o_{\mathbb P}(t)$. Consequently $g^\top p=t+o_{\mathbb P}(t)$.

Smoothness gives $f(0)-f(z)\ge4t g^\top p-2t^2$. The certificate loses at most $4\delta=o(t^2)$ before clipping, so $\ell/t^2\to2$ in probability. The extra decrease satisfies
$$
 f(z)-f(X)\ge4\lambda(g^\top q-t)-2\lambda^2.
$$
With probability tending to one the total decrease is therefore at least $[2(1+\sqrt s)-o(1)]t^2$. Safety bounds it below by zero on all other runs. This proves (2) without a tail requirement on the exploratory estimate.

## 2. A compatible alternative for each list

For the converse take a uniform unit vector $u$ independent of the tape and use **exact** reports from
$$
 f_u(x)=(2-\eta/2)\|x\|^2+(\eta/2)(u^\top x)^2-4u^\top x,
 \qquad 0<\eta\le1 .
$$
The minimizer is $u$ and the initial gap is 2. Fix the tape. For a list $A$ let $L$ be the span of its sites, $U=P_Lu$, and take $X$ to be the output when the list is selected. Reflecting $u$ across $L$ preserves all replies on that list and hence the entire adaptive path and output. Summing over the lists gives
$$
 \mathbb E_u[u^\top X]=\mathbb E_u[U^\top X] \tag{5}
$$
with the selected span on the right. This identity is unconditional on the good events used below. Dropping the nonpositive term $-\eta(u^\top X)^2/2$ in the gain now bounds its expectation by the expectation of
$$
 J=4U^\top X-(2-\eta/2)\|X\|^2 .
$$

Choose $\beta>0$ and $b=\sqrt{\eta a}/[64(1+\beta)]$. Let
$$
 K_A(w)=\{y: |y^\top z|\le w\|z\|\ \text{for every chord }z\text{ of }A\}.
$$
Project $U$ onto $K_A(b/\sqrt d)$ to get $v$. Write $r=U-v$, $\rho_A=\|r\|$. Since the constraints only involve $L$, $v\in L$ and $\rho_A=\operatorname{dist}(u,K_A(b/\sqrt d))$. Suppose
$$
 |u^\top z|\le\|z\|/2\ \text{on all chords},\qquad
 \beta\|U\|+(1+\beta)\rho_A\le 1-\eta/2 . \tag{6}
$$

Put $P_\perp=I-uu^\top$. The data $P_\perp x\mapsto-4(1+\beta)v^\top x$ on the sites have Lipschitz constant at most $L_0=5(1+\beta)b/\sqrt d$. Apply the [smoothing construction](safety.md#2-a-smooth-alternative-explanation-of-a-batch) to the data divided by $\eta$ and multiply back. This gives $H$ on $u^\perp$ with $\eta$-Lipschitz gradient, zero value and gradient at zero, and site errors at most $10L_0^2/\eta<\delta$ for $a>0$. Consider
$$
 \widetilde f(x)=(2-\eta/2)\|x\|^2+(\eta/2)(u^\top x)^2
        +4[\beta U-(1+\beta)r]^\top x+H(P_\perp x).
$$
On the sites its linear term plus the target data equals $-4u^\top x$. Its curvature lies in $[4-2\eta,4]$. By (6) the gradient norm at zero is at most $4-2\eta$, so its minimizer is in the unit ball. This is a compatible objective for the realized path. A causal error rule can clip the exact values of $f_u$ to the allowed intervals of $\widetilde f$ at every site. Per-run safety permits this witness to depend on the tape. The actual objective used for risk remains fixed independently of the tape.

Safety and strong convexity of the witness force
$$
 4U^\top X\le 4(1+1/\beta)\rho_A\|X\|-(2-\eta)\|X\|^2/\beta.
$$
Optimizing the resulting quadratic bound in $\|X\|$ gives
$$
 J\le
 \frac{4(1+1/\beta)^2}{\,2-\eta/2+(2-\eta)/\beta\,}\rho_A^2. \tag{7}
$$
Without (6) we always have $J\le4$.

## 3. The maximum over a menu

Let $w$ be a standard Gaussian in $\mathbb R^d$, $u=w/\|w\|$, and $D_A=\operatorname{dist}(w,K_A(b/2))$. On $\|w\|\ge\sqrt d/2$,
$$
 \rho_A\le D_A/\|w\|.
$$
The [Gaussian chord estimate](chords.md) gives $\mathbb E D_A^2\le R=C d e^{-\kappa b^2}$ for each fixed list, enlarging $C$ to cover $b<2$. For $D_*=\max_A D_A$,
$$
 \mathbb E D_*^2\le \min\{MR,\ (\sqrt R+\sqrt{2\log M+2})^2\}. \tag{8}
$$
The first bound sums second moments. For the second bound, distance is 1-Lipschitz and $\Pr(D_A\ge\mathbb E D_A+x)\le e^{-x^2/2}$ for $x>0$. This also follows from the Gaussian transport inequality used in the chord estimate, since conditioning on that event moves the mean distance by at least $x$ at entropy cost equal to minus the log probability. Integrate $\min(1,M e^{-x^2/2})$ against $2x\,dx$ and apply the triangle inequality in mean square. No independence among lists is needed.

For (1) take $\eta=1$, $\beta=1/4$. The second condition in (6) holds whenever $\rho_A\le1/8$. For larger distances $J\le4\le256\rho_A^2$. Failure of the chord condition on any list costs probability at most $CMd^2 e^{-\kappa d}$ by spherical caps. The small Gaussian norm costs $Ce^{-\kappa d}$. Thus for $0<a\le 2d$ the first bound of (8) gives $G\le C M e^{-\kappa' a}$, adjusting absolute constants. With $1\le B\le c_1d$ for small absolute $c_1$, the second gives $G\le C(B/d+e^{-\kappa' a})$. For larger $B$ use $G\le2$ for this last bound, and for $B=0$ use the first. Averaging over $u$ proves the worst-case assertion because every $f_u$ starts with gap 2. The case $a=0$ is trivial. If $a\ge2d$, the common reports $2\|x\|^2-2u^\top x$ are allowed for both $2\|x\|^2-4u^\top x$ and $2\|x\|^2$. The latter forces zero output and the former has gap 2 there, so $G=0$.

## 4. Leading constant

Assume the conditions for (3), allowing general $s\in(0,1]$. Choose $\eta\to0$ with $\eta a\gg\log(d/B)$, put $\epsilon=(B/d)^{1/4}$ and take
$$
 \beta=\frac{1-\eta/2-(1+2/\sqrt s)\epsilon}{\sqrt{k/d}+\epsilon}.
$$
Then $\beta\to1/\sqrt s$, $R=o(B)$ and (8) gives $\mathbb E D_*^2\le(2+o(1))B\log 2$. With probability $1-o(B/d)$, simultaneously
$$
 \|w\|\ge(1-\epsilon)\sqrt d,\qquad
 \max_A\|P_{L_A}u\|\le\sqrt{k/d}+\epsilon,\qquad
 \max_A\rho_A\le\epsilon
$$
and all lists obey the chord condition. Indeed, the first two bounds follow from Gaussian norm tails and a union bound over at most $M$ fixed subspaces of dimension at most $k$. For example bound the denominator below by $(1-\epsilon/4)\sqrt d$ and each projected norm above by $\sqrt k+\epsilon\sqrt d/4$ using chi-square tails. The third follows from the distance tail in Section 3 since $\sqrt R=o(\epsilon\sqrt d)$. The exponential costs are negligible because $d\epsilon^2=\sqrt{Bd}\gg B+\log d$.

On this event (6) holds and the coefficient in (7) tends to $2(1+\sqrt s)$. Also $\rho_A^2\le D_*^2/[(1-\epsilon)^2d]$. Apply (5) before splitting the expectation into the event and its complement. Using $J\le4$ on the complement gives
$$
 G(d,c;B)\le [2(1+\sqrt s)+o(1)]\,2B\log(2)/d .
$$
Together with (2) this proves the claimed asymptotic formula.
