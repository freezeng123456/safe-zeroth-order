# The exact cost of safe movement in the high-noise tail

Let $0<D\le .1$, $\epsilon=\delta/D$, $k=\lfloor d/2\rfloor$. Assume
$$
 \epsilon\to0,\qquad d\epsilon^2/\log d\to\infty .
$$
Allow $D$ to vary arbitrarily in the stated range. For the full class of 1-strongly convex, 4-smooth functions on $\mathbb R^d$ with minimizer in the closed unit ball, query and return points in that ball. An initial report of zero at zero is free. The clean objective is fixed before private randomness. Each error is bounded by $\delta$ and may use the history and current query. The output must never worsen the clean value at zero on **any** admissible instance, including a stationary start. The gap restriction $\Delta=f(0)-\min f\in[D,2D]$ applies only to scoring. Algorithms and oracles are measurable.

Let $G$ be the supremum over safe private adaptive algorithms of the worst expected fractional decrease $\mathbb E[(f(0)-f(X))/\Delta]$ on the scored instances. Let $P$ be the analogous value for the probability of strict improvement. Then
$$
 \boxed{\displaystyle \lim\frac{\log G}{d\epsilon}
        =\lim\frac{\log P}{d\epsilon}=-\frac32 .}
$$
Two fixed antipodal queries suffice for both lower bounds. The upper bound holds even for the probability of any nonzero output by a fully adaptive rule and only requires safety **in expectation on each stationary instance**. Thus adaptation cannot improve this leading exponent. No claim about subexponential factors follows.

## Two calls attain the exponent

Draw a uniform unit vector $v$, set $h=\sqrt{8\delta/3}$, and read $Y_-,Y_+$ at $-hv,hv$. Use
$$
 m=\left[\frac{Y_--Y_+}{2h}-\frac{\delta}{h}-\frac34h\right]_+,
 \qquad X=mv/4 .
$$
The radius is feasible for all sufficiently small $\epsilon$. With $g=\nabla f(0)$ and $R(x)=f(x)-f(0)-g^\top x$, both remainders on the probes lie in $[h^2/2,2h^2]$. Thus $m>0$ implies $m\le-g^\top v\le4$, using the minimizer radius. Smoothness gives decrease at least $m^2/8$ in every case. Neither this certificate nor the paid locations use $D$.

On a scored instance put $u=-g/\|g\|$ and $l=u^\top v$. Strong convexity gives $\|g\|\ge\sqrt{2D}$. At each fixed positive $l$, pair $v$ with $v'=2lu-v$, preserving its conditional uniform law. The remainder is $4h$-Lipschitz on the radius-$h$ ball. For $A(v)=R(-hv)-R(hv)$,
$$
 A(v)+A(v')=[R(-hv)-R(hv')]+[R(-hv')-R(hv)]\ge-16lh^2 ,
$$
because both distances are $2lh$. At least half the directions at that latitude have $A(v)\ge-8lh^2$. There, under every error strategy,
$$
 m\ge(\sqrt{2D}-4h)l-2\delta/h-3h/4
   =(\sqrt{2D}-4h)l-\sqrt{6\delta}.
$$
For any fixed $b>0$, when $l\ge(\sqrt3+b)\sqrt\epsilon$ this is at least $b\sqrt{\delta/2}$ eventually, uniformly in $D$. Hence
$$
 G\ \ge\ \frac{b^2\epsilon}{64}\Pr\{u^\top v\ge(\sqrt3+b)\sqrt\epsilon\}.
$$
Here the factor $1/2$ for the paired directions and $\Delta\le2D$ are included. For fixed $s>0$ this cap at $s\sqrt\epsilon$ has log probability $-(s^2/2+o(1))d\epsilon$. Indeed the density is proportional to $(1-l^2)^{(d-3)/2}$ with a polynomial normalizer. Integrate over a width $1/d$ above the threshold for the lower bound and use monotonicity for the upper. The discarded logarithms including $\log\epsilon$ are $o(d\epsilon)$. Send $b$ down to zero. As $G\le P$, this proves both lower bounds.

## A fixed hard family

Use normalized coordinates $z=x/\sqrt D$ and function values divided by $D$, so the error allowance is $\epsilon$ and Hessian bounds are unchanged. We first taper a scalar coordinate without losing the curvature control. For $r\ge0$ define
$$
 M(r)=
 \begin{cases}
 r&0\le r\le1,\\
 r-(r-1)^2/4&1\le r\le5,\\
 (7-r)^2/4&5\le r\le7,\\
 0&r\ge7,
 \end{cases}
 \qquad \chi(r)=M(r)/r,\quad \chi(0)=1 .
$$
For $T\ge1$ put $s_v(z)=\langle v,z\rangle\chi(\|z\|/T)$. For any vector $v$,
$$
 |s_v|\le 2T\|v\|,\qquad
 \|\nabla s_v\|\le\|v\|,\qquad
 \|\nabla^2s_v\|_{\rm op}\le\frac{\sqrt5}{4T}\|v\|.
 \tag{1}
$$
Indeed $0\le M\le2$, $|M'|\le1$, $0\le\chi\le1$. In radial and tangent coordinates write $v=(p,w)$. The gradient has components $(pM',w\chi)$. The Hessian multiplied by $T$ has radial entry $pM''$, off-diagonal vector $w\chi'$, and tangential block $p\chi'I$. Its norm is at most $|p|/2+\|w\|/4$, using $|M''|\le1/2$ and $|\chi'|\le1/4$. Hessian statements here and below hold almost everywhere. All gradients are continuous and locally Lipschitz, so these bounds give the global curvature inequalities, for example by mollification.

Fix $0<\eta<1$. Write
$$
 T=2/\eta,\quad q(z)=5\|z\|^2/4,\quad
 g_0=\sqrt{2(1+\eta)},\quad r_* =g_0/(1+\eta),\quad B=3/2-\eta .
$$
Let $p(0)=0$ and $p'(s)=g_0+B\operatorname{clip}(s,0,r_*)$. Define
$$
 t_v(z)=p(s_v(z)),\qquad F_v(z)=q(z)-t_v(z).
$$
Since $g_0\le p'\le(5/2)r_*\le5/\sqrt2$, (1) gives
$$
 \|\nabla^2 t_v\|_{\rm op}\le B\|v\|^2+(2/T)\|v\| .
 \tag{2}
$$
In particular $F_u$ has curvature in $[1,4]$ for unit $u$. At $r_*u$ the taper is flat and the gradient vanishes. Along $su$, $0\le s\le r_*$, the objective equals $(1+\eta)s^2/2-g_0s$, hence $F_u(0)-\min F_u=1$. The **actual** clean objective is
$$
 f_u(x)=D F_u(x/\sqrt D).
$$
Its minimizer norm $r_*\sqrt D$ is below one and its gap is $D$. Choose $u$ uniformly before the private tape. The reduced curvature in the signal direction makes $g_0$ approach $\sqrt2$. A purely linear perturbation of $q$ would require $g_0=\sqrt5$ at this gap and would lose the matching constant.

## Causal oracle and stationary alternative

Fix $0<\alpha<1/3$. Put $W=4(1-3\alpha)\epsilon$ and define the odd function $H$ by
$$
 H(0)=0,\qquad H'(s)=(1-|s|/W)_+.
$$
Thus $|H|\le W/2$ and $s-H(s)$ is 1-Lipschitz. The oracle keeps a span $V$ initially zero and uses $v=\Pi_Vu$. At normalized query $z$ it tests
$$
 |t_u(z)-t_v(z)|>\alpha\epsilon .\tag{3}
$$
If true, add $z$ to the span and update $v$ before replying, making $t_u(z)=t_v(z)$. Return the normalized report
$$
 q(z)-t_v(z)+H(t_v(z))/2 .
$$
Its error is at most $(1-2\alpha)\epsilon$. This is a deterministic causal strategy for each fixed $u$. The origin always receives zero. If repeated sites must agree, cache their original replies and skip the test on repetitions.

For analysis only, after all queries keep adding any previous site that violates (3) until none does. Each addition increases the span dimension, so closure takes finitely many steps. Let $v_f$ be the final projection. At every queried site, $t_{v_f}$ and $t_v$ at the time of the report differ by at most $2\alpha\epsilon$ as both are close to $t_u$. Hence the stationary candidate
$$
 L_{v_f}(z)=q(z)-t_{v_f}(z)+H(t_{v_f}(z))
$$
fits each original report within $2\alpha\epsilon+W/4=(1-\alpha)\epsilon$. This uses the Lipschitz bound on $s-H(s)$, and leaves strict slack. Its gradient is zero at zero.

Choose any constant
$$
 0<a<\frac{3(1-3\alpha)}{1+\eta}.
 \tag{4}
$$
If $\|v_f\|^2\le a\epsilon$, the candidate has curvature in $[1,4]$ for all sufficiently small $\epsilon$. To see this, the perturbation of $q$ in $L_v$ has Hessian norm bounded by
$$
 B\|v\|^2+(2/T)\|v\|
    +\frac{(g_0+BW/g_0)^2\|v\|^2}{W}. \tag{5}
$$
The last term is only needed where $|p(s_v)|\le W$, which implies $|s_v|\le W/g_0$. This is why the small local slope $g_0$ controls the estimate. At $\|v\|^2\le a\epsilon$ the limsup of (5) is at most $(1+\eta)a/[2(1-3\alpha)]<3/2$. The stationary minimizer is therefore unique. After rescaling, safety forces $X=0$ on these transcripts.

**Quantifier check.** Per-run safety permits the candidate to depend on the transcript. Even if safety holds only in expectation separately for each stationary instance, fix $u$ and take a countable dense subset of vectors in the ball $\|v\|^2\le a\epsilon$. For each vector precommit the stationary objective $D L_v(x/\sqrt D)$ and a causal strategy simulating the true $u$-oracle on the received query sequence and clipping each simulated answer to its legal interval. Each stationary run must output zero almost surely by strong convexity. On a common probability-one set of private tapes all those implications hold. Whenever $v_f$ is small, strict slack and continuity at the finitely many queried sites give a dense-set member reproducing that transcript exactly. Induction over the same tape gives the same output. The actual objective and strategy used to measure performance have been fixed for this $u$ throughout.

## Probability of revealing enough of the direction

Whenever a site is added, let $e$ be its unit component orthogonal to the previous span. By (1) and $|p'|\le5/\sqrt2$,
$$
 \alpha\epsilon<|t_u(z)-t_v(z)|
 \le 5\sqrt2\,T |u^\top e| .
$$
Thus the squared norm of the projection increases by more than $\alpha^2\epsilon^2/(50T^2)$. If the final norm squared exceeds $a\epsilon$, the first crossing has occurred by
$$
 n=\min\left\{k,\left\lceil\frac{50a T^2}{\alpha^2\epsilon}\right\rceil\right\}
$$
additions, including closure.

Fix the algorithm's tape. Do **not** assume that the unexplored direction is Haar conditional on previous failed tests. Instead enumerate two disjoint sets of query indices, $I$ for online additions through the crossing and $J$ for closure additions through the crossing, with $j=|I|+|J|\le n$. For each pair replay the policy, forcing additions precisely on $I$ and skipping all tests, whether they would pass or fail. Generate reports from the resulting projections. After the replay append the sites in $J$ in increasing order. The final span is independent of the order of those appended sites. If a crossing occurs during online queries, take $J$ empty and force no further additions. All queries through the crossing then agree with the true run. If the crossing is during closure, the entire online replay agrees. Policies can be extended by arbitrary legal query choices on unreachable histories, and early stops padded by ignored origin queries.

For any one prescribed pair, newly used orthogonal directions depend only on the tape and earlier projection values. The residual is now conditionally uniform by rotational invariance. If a prescribed site adds no dimension, pad with a measurable fresh orthogonal direction for the probability bound, keeping the algorithm's actual replay span separate. Equivalently, expose a basis of a growing auxiliary span containing the replay span, adding one vector per prescribed site. The resulting squared projection $Z_j$ has the law of the squared length of the first $j$ coordinates of a uniform unit vector. For $0<\lambda<1$,
$$
 \mathbb E e^{\lambda d Z_j/2}\le(1-\lambda)^{-j/2}.
$$
Indeed replace $d$ by an independent chi-square variable of mean $d$ by Jensen. The product of that variable and $Z_j$ is chi-square with $j$ degrees of freedom.

A union bound over the forced replays therefore gives
$$
 \Pr\{\|v_f\|^2>a\epsilon\}
 \le e^{-\lambda d a\epsilon/2}
   \sum_{j=0}^n {k\choose j}\left(\frac2{\sqrt{1-\lambda}}\right)^j
 \le \exp\left[-\frac{\lambda d a\epsilon}2
            + n\log\frac{2 e k}{n\sqrt{1-\lambda}}\right].\tag{6}
$$
For fixed $\eta,\alpha,a,\lambda$, the additive term is $O((\log d)/\epsilon)=o(d\epsilon)$. The estimate survives averaging over private tapes. Averaging over $u$ supplies a single fixed clean objective and strategy with at most this probability of any movement. Fractional decrease is at most one. Take the dimension limit first, then let $\lambda\uparrow1$, $\alpha,\eta\downarrow0$ and $a\uparrow3$ subject to (4). This proves the upper exponent.

For a finite bound, use (6) when (5) evaluated at $\|v\|=\sqrt{a\epsilon}$ is at most $3/2$, capping the probability at one. The asymptotic logarithmic result does not imply a numerical crossover at moderate $d$.
