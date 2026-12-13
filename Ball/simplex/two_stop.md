# Two adaptive readings have sharp worst-case success probability one half

Let $R\ge3$. The objective is globally 1-strongly convex and 4-smooth on the line, with minimizer $m\in[0,R]$. Queries and the output belong to $[-R,R]$. The initial report $y(0)=0$ has the same error allowance $3/2$ as each paid reading. A fixed objective precedes private randomness. Errors may respond to observed queries and past reports. Write $\Delta=f(0)-f(m)$.

Require only that the output $X$ satisfy $\mathbb E f(X)\le f(0)$ for every stationary instance ($m=0$) and every admissible error strategy. On each such instance, strong convexity forces $X=0$ almost surely. Then
$$
 \sup_{\text{safe two-call policies}}\ 
 \inf_{f,\,\mathrm{errors}:\,\Delta>3}
 \Pr\{f(X)<f(0)\}=\tfrac12.
$$
The lower guarantee uses two nonadaptive sites and never increases the objective on any instance. Its expected decrease is strictly positive for each $\Delta>3$. No deterministic two-call policy guarantees strict descent there, even with adaptation. Three fixed readings suffice for certain descent. These statements concern a known minimizer direction.

## A matching strategy

Choose $t$ uniformly from $\{2,3\}$ and read $-1,t$. Set
$$
 B_t=y(-1)-y(t)-5+t^2/2,\qquad
 b=[B_t]_+/(1+t),\qquad X=b/4 .
$$
Write $g=-f'(0)\ge0$. The curvature bounds give
$f(-1)\le f(0)+g+2$ and $f(t)\ge f(0)-tg+t^2/2$. Thus $b\le g\le4m$ and the clean decrease is at least $b^2/8$.

For any admissible replies,
$$
 B_t\ge g+f(0)-f(t)+t^2/2-15/2
 \ge g+\Delta-2(t-m)^2+t^2/2-15/2.
$$
Suppose $\Delta>3$. If $m\le2$, then $g\ge 5/2+2(m-2)^2$. Indeed $-f'(s)\le\min(g-s,4(m-s))$ on $[0,m]$, so
$$
 3<\Delta\le gm-m^2/2-(g-m)^2/6.
$$
Consequently $m>\sqrt{3/2}$ and $g>4m-\sqrt{12m^2-18}$. For $u=m-3/2\in(-0.28,0.5]$, $3+6u-2u^2>0$ and
$$
 (3+6u-2u^2)^2-(12m^2-18)=4u^2(3-6u+u^2)\ge0,
$$
which gives the asserted bound. Therefore $B_2\ge\Delta-3$. If $2\le m\le3$, then $g\ge m\ge2(3-m)^2$ and $B_3\ge\Delta-3$. For $m\ge3$, integration gives $f(0)-f(3)\ge3m-9/2$, hence $B_3\ge4m-15/2\ge9/2$. The correct pair always works, independently of errors. In particular,
$$
 \mathbb E[f(0)-f(X)]\ge \min(\Delta-3,9/2)^2/256 .
$$
With all three sites, take the larger certified $b$.

## Two fixed alternatives force failure on half the random seeds

Construct $F,H$ by $F(0)=3/4$, $H(0)=-3/4$, $F'(0)=-3$, $H'(0)=0$ and the following a.e. curvatures.

| interval | $F''$ | $H''$ |
|---|---:|---:|
| $(-\infty,-3)$ | $5/2$ | $5/2$ |
| $(-3,-2)$ | 4 | 1 |
| $(-2,0)$ | 1 | 4 |
| $(0,1)$ | 1 | 1 |
| $(1,3)$ | 4 | 1 |
| $(3,4)$ | 1 | 4 |
| $(4,\infty)$ | $5/2$ | $5/2$ |

The minimizer of $F$ is $3/2$ with gap 3. Put $M=(F+H)/2$ and $D=(F-H)/2$. Direct integration gives
$$
 D(-1+v)=3/2-3v^2/4,\qquad
 D(2+v)=-3/2+3v^2/4\qquad (|v|\le1).
$$
Elsewhere $|D|\le3/4$, with $D=0$ on both exterior rays outside $[-3,4]$.

Take $\epsilon=1/20000$. Let $T(x)=x$ on $[-3,4]$, with $T'$ tapering linearly from 1 to 0 over one unit on either side and staying zero beyond. Thus $|1/2-T|\le4$. Define
$$
 A=F+\epsilon(1/2-T),\qquad
 Q(x)=5/4-(247/100)x+x^2/2,\qquad
 H_\pm=H\pm2\epsilon .
$$
All four satisfy the class assumptions, including the initial reading. The taper acts only where $F''=5/2$. The two nonstationary alternatives have minimizers $3/2+\epsilon/4$ and $247/100$, with gaps $3+3\epsilon/2+\epsilon^2/8$ and $3.05045$.

Let $U,V$ be the closed windows of radius $1/50$ around $-1,2$ respectively. On $A$ answer every query by
$$
 Y(x)=M(x)+\epsilon(1/2-T(x)),
$$
using zero at the origin on any repeat. This is legal since $|D|\le3/2$. On the complement of $V$, $Y$ also fits $H_+$, and on the complement of $U$ it fits $H_-$. To check this off both windows, $|D|\le3/2-3/10000$ and the shift costs at most $6\epsilon=3/10000$. On $U$, $Y-H_+=D+\epsilon(1/2-x-2)$ where the correction is between $-0.52\epsilon$ and $-0.48\epsilon$. On $V$ the signs reverse for $Y-H_-$. These checks permit fixed stationary strategies that clip $Y$ into their respective legal answer intervals. Hence, up to a null set of seeds, on $A$ any run that misses at least one window returns zero.

On $Q$, use the same first reply $Y$ whenever legal, clipping otherwise. If the first query was in $U$ and the second in $V$, give $M+2\epsilon$ at the second. If the order was reversed give $M-2\epsilon$. Else answer truthfully, with zero on a repeat of the origin. The prescribed window replies all fit $Q$. In fact
$$
 (Q-M)(-1+v)=1.47+0.53v-0.75v^2,\qquad
 (Q-M)(2+v)=-1.44-2.47v-0.75v^2 .
$$
On either window the first and second shifts from $M$ have magnitude at most $2\epsilon$. The exact absolute-error bounds are $1.481$ on $U$ and $1.4898$ on $V$.

Couple both runs by the same private seed. Every run on $A$ hitting both windows therefore has identical queries on $Q$, since the first answer agrees. The two answers on $Q$ fit $H_+$ in the first order and $H_-$ in the reverse order. For each order one fixed stationary strategy uses the clipped $Y$ first and $M\pm2\epsilon$ second, with zero on repeats of the origin. Thus almost every such seed returns zero on $Q$. The stationary arguments use only finitely many fixed strategies, so no uncountable union of null sets is needed. Early stopping can be padded by ignored zero queries.

If $p$ is the probability of hitting both windows on $A$, then the probabilities of returning zero are at least $1-p$ on $A$ and $p$ on $Q$. One fixed alternative therefore forces probability at least $1/2$ of no movement. The second reply on $Q$ uses observed query order, as permitted by the reactive model. The bound also holds with the stricter gap promise $\Delta\ge3+3/40000$.
