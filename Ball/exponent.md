# The exponential rate for safe feedback

[Oracle model](README.md#1-exactly-what-the-algorithm-knows) · [Threshold](threshold.md) · [Finite menus](menus.md) · [Opposite probes](codebook.md#4-opposite-probes-near-the-noise-threshold)

Let $G$ be 2 minus the minimax worst expected gap with $k=\lfloor d/2\rfloor$, safety on every run, and at most $2^B$ possible query lists for each fixed private tape. Write $\delta=c/\sqrt d$, $a=d\delta$, $b=B\log 2$. All logarithms are natural.

Suppose $\log d\ll a\ll d$ and $b/a\to r\in[0,3/16]$. For $r>0$ assume also $c\to0$. Then
$$
 \boxed{\log G=b-3a/16+o(a).} \tag{1}
$$
In particular a single batch, or any $B=o(a)$, has gain $\exp[-(3/16+o(1))a]$ even when $c$ does not vanish. A single randomly oriented pair suffices for this exponential rate. With a positive limiting ratio $r<3/16$, the factor $2^B$ in the rate comes from searching a private code before choosing the pair.

For $\log d\ll B\ll d$, $c\to0$, put $t^2=2b/d$ and assume $\delta/t^2\to\lambda\in(0,\infty)$. Write $\tau=\sqrt{3\lambda/8}$. Formula (1) gives $\log G/b\to 1-\tau^2$ for $\tau\ge1$. In addition,
$$
 \boxed{\limsup G/t^2\le 32(1-\tau)_+\big[1+8(1-\tau)_+\big].} \tag{2}
$$
At $\tau=1$ the gain is therefore $o(t^2)$, even though its logarithm is $o(B)$. Section 4 sharpens (2) as the threshold is approached from below.

## 1. The cost of an exceptional list

Let $w=\sqrt{3\delta/8}$, so $dw^2/2=3a/16$. For $r<3/16$ choose a fixed $0<\rho<1$ with $3\rho^2/16>r$. In [the common oracle](threshold.md#1-a-common-error-rule-for-a-large-menu) use $T=\rho w$ and a fixed $M\in(3\rho^2/2,3/2)$. This leaves a fixed fractional margin in $4T^2/M<\delta$. The cutoff, smoothing and compatibility arguments there only require this margin and $T\to0$.

For a fixed tape and list, let $K$ be the set of vectors satisfying all chord slabs of threshold $\xi T\sqrt d/2$, where $\xi>0$ is fixed as in that construction. For a standard Gaussian $Z$, the probability of violating any of these $O(d^2)$ slabs is $O(d^2\exp[-\Omega_\xi(a)])$. Since $0\in K$, Cauchy–Schwarz gives $\mathbb E\operatorname{dist}(Z,K)=o(1)$. With $\epsilon_d=(a/d)^{1/4}$ the probability that $\|Z\|<(1-\epsilon_d)\sqrt d$ is $\exp[-\omega(a)]$ or smaller. Gaussian concentration of distance and the union bound give
$$
 \Pr\{\exists K:\operatorname{dist}(Z,K)>(1-\epsilon_d)T\sqrt d\}
 \le \exp[b-3\rho^2 a/16+o(a)].
$$
Outside these exceptions, dividing the projections by $\|Z\|$ gives the decomposition in [threshold (3)](threshold.md#2-what-all-the-menus-can-see) simultaneously for all lists. The common reports are causal. A compatible function minimized at zero forces the output to be zero. The true objective has starting gap 2, so the contribution from the exceptions is at most twice their probability. Average over the tape and the independent uniform direction $Z/\|Z\|$, then let $\rho\uparrow1$. This proves the upper bound in (1). At $r=3/16$ the trivial bound $G\le2$ suffices for this step.

## 2. Rare directions suffice

Fix $\alpha>1$, put $\gamma=8\alpha/3$, and use the pair $\pm\gamma w p$ for a unit direction $p$ chosen below. These sites are in the ball eventually. Set
$$
 U=\frac{Y(\gamma w p)-Y(-\gamma w p)}{2\gamma w}
        +\frac34\gamma w+\frac{\delta}{\gamma w},
 \qquad X=p\min\{1,(-U)_+/4\}.
$$
The two half-segments have curvatures between 1 and 4. Hence $\nabla f(0)^\top p\le U$ on every run, even with reactive errors. Smoothness certifies decrease at least $2\|X\|^2$.

It suffices to analyze arbitrary objective and error sequences along which the starting gap tends to 2. A gap bounded away from 2 already gives a constant contribution to $2-\mathbb E[f(X)-\min f]$ by safety. In the former case $g=-\nabla f(0)/4$ has norm tending to one by [the starting gap inequality](bounds.md#a-single-projection-inequality).

We exhibit an event $E$ used only for analysis, with
$$
 \log\Pr(E)=b-3\alpha^2a/16+o(a),\qquad
 g^\top p/w\longrightarrow\alpha \quad\text{in probability given }E. \tag{3}
$$
Conditionally on $E$ there will also be a coupling to a uniform sphere vector $W$ with $\|p-W\|\to0$ in probability. The required cap estimate is $\log\Pr(H>x)=-(1+o(1))nx^2/2$ for a coordinate $H$ on the unit sphere in dimension $n$, $x\to0$ and $nx^2\to\infty$, as proved in [the code calculation](codebook.md#2-the-effective-sampling-fraction).

* **When $r=0$**, take $p$ uniform on the sphere and $E=\{p^\top g/\|g\|\ge\alpha w\}$. The cap estimate gives (3) since $b=o(a)$. Applying it at $\alpha+\epsilon$ for each fixed $\epsilon>0$ proves the conditional convergence. Replace the coordinate along $g$ by an independent ordinary sphere coordinate, keeping the normalized perpendicular part and rescaling it to unit total length. This gives $W$ with the required conditional law and coupling. Neither the choice of $p$ nor the output rule needs $g$.

* **When $r>0$**, take $k-2$ initial centered probes and use the [private code](menus.md#1-a-safe-construction-using-one-adaptive-site) in their rank $n=k-3$ centered span. Denote the normalized estimated projection by $q$. Generate all $2^B$ candidate directions independently in fixed frame coordinates, privately and independently of the first replies. Choose $p$ maximizing $q^\top p$. Take $E=\{q^\top p\ge\alpha w\sqrt{d/n}\}$. Given any first history and frame, one candidate succeeds with probability $p_0=\exp[-3\alpha^2a/16+o(a)]$. The product $2^B p_0$ vanishes exponentially in $a$, so $\Pr(E)=1-(1-p_0)^{2^B}\sim2^B p_0$. The conditional probability of $E$ is constant across histories. The centered estimate therefore still satisfies $g^\top q=\sqrt{n/d}+o_{\Pr}(1)$ given $E$. Testing at $\alpha+\epsilon$ again gives $q^\top p/(w\sqrt{d/n})\to\alpha$ conditionally. The normalized perpendicular part is uniform in the span orthogonal to $q$, independently of the winning coordinate. Its scalar product with $g$ is $O_{\Pr}(n^{-1/2})=o_{\Pr}(w)$, proving (3). Replacing the winning coordinate by an ordinary independent sphere coordinate as above gives a uniform direction in the centered span. Since $E$ leaves the Haar frame law unchanged, this replacement is marginally uniform in the ambient space given $E$.

For unit $v$, the remainder
$$
 A(v)=\frac{f(\gamma wv)-f(0)-\gamma w\nabla f(0)^\top v}{w^2}
$$
is $4\gamma^2$-Lipschitz. By spherical Poincaré, symmetry and the conditional coupling, $A(p)-A(-p)=o_{\Pr}(1)$ given $E$. In particular the noise can increase the certified slope above the clean secant by at most $2\delta/(\gamma w)$. Thus, conditionally,
$$
 U/w\le -4\alpha+3\gamma/4+16/(3\gamma)+o_{\Pr}(1)
       =-2\alpha+2/\alpha+o_{\Pr}(1).
$$
This is strictly negative with a fixed margin with probability tending to one. The resulting expected gain is at least a positive constant times $w^2\Pr(E)$, with safety on the remaining runs. Since $|\log w^2|=o(a)$, (3) and $\alpha\downarrow1$ give the lower bound in (1). The argument holds along any sequence approaching the worst case, since a subsequence with starting gaps bounded away from 2 cannot violate this exponential lower bound.

## 3. At the threshold, the gain is smaller than the menu scale

We prove (2) by constructing two compatible alternatives on the same transcript. The first bounds the step length. The second controls the part of its direction that could produce a large expected decrease.

Take a fixed small $\epsilon>0$, $T=(1+\epsilon)t$, $1<m<4$, a uniform unit vector $u$ and $P=I-uu^\top$. Define
$$
 Q(x)=\tfrac m2\|x\|^2+\tfrac{4-m}2(u^\top x)^2,
 \qquad f_u(x)=Q(x)-4u^\top x .
$$
The minimizer is $u$ and the starting gap is 2. Let $D$ be bounded with bounded Lipschitz derivative, $D(0)=0$, $D'(0)=4-h$, $0\le h\le4$. Suppose for some fixed $\mu>0$
$$
 \|D\|_\infty<2\lambda/(1+\epsilon)^2,\qquad
 m,\ m+D''(z)\in[1+\mu,4-\mu]\quad\text{almost everywhere}. \tag{4}
$$
With the smooth radial cutoff $\chi$ from [the threshold proof](threshold.md#1-a-common-error-rule-for-a-large-menu), equal to one through 1 and zero from 2 on, report
$$
 Y(x)=f_u(x)+\tfrac12 T^2\chi(\|x\|/(RT))D(u^\top x/T^2).
$$
This is a legal causal rule for large $d$, including at zero. It depends on $u$ only through $u^\top x$.

Fix the tape and a list with span $L$, and put $U=P_Lu$. With probability $1-e^{-\Omega(B)}$, for every list we can choose a vector $r$ of norm at most $T$ such that $|(u-r)^\top z|\le\xi T\|z\|$ on all its chords, by [threshold (3)](threshold.md#2-what-all-the-menus-can-see). Here $\xi>0$ can be any sufficiently small fixed number. In particular,
$$
 |u^\top z-r^\top Pz|\le [\xi+(1+\xi)T]T\|z\|,\qquad
 \|Pz\|\ge\|z\|/2.
$$
For each $\beta\in\{0,1/8\}$ consider the alternative
$$
 \widetilde f_\beta(x)=Q(x)-4r^\top Px+4\beta(U-Pr)^\top x
       +H_\beta(Px)+T^2\chi(\|Px\|/(RT))D(r^\top Px/T^2).
 \tag{5}
$$
On the listed sites assign $Px\mapsto-4(1+\beta)(u^\top x-r^\top Px)$. These values compensate exactly for the difference of the linear parts. Their Lipschitz constant is $O((\xi+T)T)$. By [the smoothing lemma](safety.md#2-a-smooth-alternative-explanation-of-a-batch) choose $H_\beta$ with zero value and gradient at zero, gradient Lipschitz constant at most $\nu\le\mu/3$ and errors on these data $O((\xi+T)^2T^2/\nu)$.

For clarity, the second derivative of the last term in (5) on $u^\perp$ consists of
$$
 \chi D''(r^\top Px/T^2)\,(Pr)(Pr)^\top/T^2
$$
and cutoff terms of norm $O_D(1/R+1/R^2)$. The first matrix keeps the perturbed transverse curvature within (4) because $\|Pr\|\le T$. Choose $R$ large enough to keep the remaining terms below $\mu/3$. The curvature along $u$ is 4. The gradient at zero is
$$
 4\beta(U-Pr)-hPr,
$$
whose norm is at most $4\beta(1+T)+hT<1$ eventually. Thus both alternatives have minimizers in the ball. When either cutoff is active at a listed site, $\|x\|\le4RT$. The two arguments of $D$ then differ by $O_R(\xi+T)$ and the cutoff arguments differ by $O(T)$. Therefore
$$
 |\widetilde f_\beta(x)-Y(x)|\le T^2\left[\tfrac12\|D\|_\infty+
   O_{D,R}(\xi+T)+O((\xi+T)^2/\nu)\right]<\delta
$$
by first choosing $\xi$ small, then $d$ large. Each alternative can clip the same causal rule $Y$ to its own admissible intervals. This preserves the entire selected path. Safety consequently applies to both alternatives, even though the risk is evaluated only on $f_u$.

Using strong convexity at zero for $\beta=0$ and then $\beta=1/8$ gives
$$
 \|X\|\le 2hT,\qquad U^\top X\le (Pr)^\top X+2hT\|X\|
                            \le (1+2h)T\|X\| . \tag{6}
$$
Reflecting $u$ across the selected span preserves the reports on that list. As in [the menu reflection argument](menus.md#2-a-compatible-alternative-for-each-list), $\mathbb E[u^\top X]=\mathbb E[U^\top X]$ before restricting to the good event. Hence the mean gain on the test distribution is at most $4\mathbb E[U^\top X]\le8h(1+2h)T^2+O(e^{-\Omega(B)})$. The last term is $o(t^2)$.

To prove (2), take $m=5/2$, $0<\rho<\min(1,\tau)$, and $D'(z)=(4\rho-M|z|)_+$ with $M<3/2$ close enough to $3/2$. Then $h=4(1-\rho)$, $\|D\|_\infty=8\rho^2/M$, and (4) holds for all sufficiently small $\epsilon$. Send $\epsilon$ to zero and $\rho$ up to $\min(1,\tau)$.

## 4. Sharp approach from below

Put $\eta=1-\tau>0$. In the iterated limit, first taking $d\to\infty$ at any fixed sufficiently small $\eta$, the two sides match to first order.
$$
 \boxed{
 (128/7-O(\sqrt\eta))\eta\ \le\ \liminf G/t^2
 \ \le\ \limsup G/t^2\ \le\ (128/7+O(\sqrt\eta))\eta .
 } \tag{7}
$$
This leaves open the scale of the transition when $\eta$ itself varies with dimension.

For the lower bound use [the two-probe certificate](codebook.md#4-opposite-probes-near-the-noise-threshold) with $\gamma=8/3$, $\alpha=32\eta/7-\eta^{3/2}$. Its margin is
$$
 4-\alpha/2-\frac{3\gamma^2}{2(2\gamma-\alpha)}-2\lambda/\gamma
 =4\eta-7\alpha/8+O(\eta^2)>0.
$$
The guaranteed normalized gain is at least $\alpha(4-2\alpha)$ in the limit, proving the first inequality.

For the upper bound we allow a short interval of high positive curvature on the side of the alternative where a safe algorithm would move. In (4) take
$$
 m=5/2+18\eta/7,\qquad l=16\eta/7,\qquad
 h_0=52\eta/7+\eta^{3/2},\qquad A=4-h_0 .
$$
Set $D_0(0)=0$ and prescribe
$$
 D_0'(y)=
 \begin{cases}
 (A+(4-m)y)_+, & y\le l,\\
 (A+3l-(m-1)y)_+, & y\ge l .
 \end{cases}
$$
The two formulas agree at $l$. The magnitudes of its negative and positive plateaus are respectively
$$
 \frac{A^2}{2(4-m)},\qquad
 \frac{(A+3l)^2}{2(m-1)}-\frac32 l^2 .
$$
Both equal $(16/3)[1-2\eta-\eta^{3/2}/2+O(\eta^2)]$, strictly less than $2\lambda=(16/3)(1-\eta)^2$. Set $D=(1-\eta^2)D_0$ to leave a curvature margin of order $\eta^2$. This verifies (4) for sufficiently small fixed $\epsilon$ and yields $h=h_0+O(\eta^2)$. Choose $\nu\le\min(\mu/3,\eta^2)$.

By (6) we have $\|X\|\le2hT$, so the cutoff in (5) equals one at $X$ for $R$ sufficiently large. Let $y=r^\top PX/T^2$. Then $|y|\le2h$ and $\|X\|^2\ge y^2 T^2$. Using $H_0(PX)\ge-\nu\|X\|^2/2$, safety for (5) with $\beta=0$ implies
$$
 (m-\nu)y^2/2-4y+D(y)\le0 . \tag{8}
$$
Write $y=\eta v$. For bounded $v$ the left side divided by $\eta^2$ is
$$
 -\tfrac{52}{7}v+2v^2-\tfrac32(v-16/7)_+^2+O(\sqrt\eta).
$$
The leading function vanishes at $v=32/7$ and has derivative 4 there, increasing thereafter. Hence (8) forces $y\le(32/7+O(\sqrt\eta))\eta$. The middle bound in (6) gives
$$
 U^\top X\le T^2(y+4h^2)\le (32/7+O(\sqrt\eta))\eta T^2 .
$$
Applying reflection before splitting off the exceptional event and then sending $\epsilon$ to zero proves the upper bound in (7).
