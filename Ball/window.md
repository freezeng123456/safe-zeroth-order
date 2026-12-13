# The width and location of the safe feedback transition

[Model](README.md) · [Feedback budget](menus.md) · [Earlier critical bounds](critical.md) · [Interior curve](curve.md)

Let $k=\lfloor d/2\rfloor$. Each fixed private tape permits at most $2^B$ ordered lists of sites as the replies vary. The output may use every real reply and must satisfy $f(X)\le f(0)$ on every run. Use the [original information model](README.md#1-exactly-what-the-algorithm-knows), including the initial report zero, unknown additive offset and causal errors bounded by $\delta=c/\sqrt d$. Write $G$ for 2 minus the optimal worst expected gap under these restrictions.

All logarithms are natural. Put
$$
 b=B\log 2,\qquad t^2=2b/d,\qquad
 \lambda_d=\delta/t^2=8/3+\Delta,\qquad \tau^2=3\lambda_d/8,
$$
$$
 L=\log d-\tfrac12\log B-\tfrac38 b\Delta,\qquad
 m=\frac{1+L_+}{B},\qquad
 W=\frac{1+L_+}{d}\exp(\min\{0,L\}).
$$
Suppose $\log d=o(B)$, $c\to0$ and $\Delta\to0$. Then
$$
 \boxed{G=O(W),\qquad G=\Theta(W)\ \text{if also }c=o(m).} \tag{1}
$$
Here $B$ is an integer. The assumptions imply $c\asymp B/\sqrt d$, $B=o(\sqrt d)$ and $m=o(1)$. In particular the matching result holds throughout this regime for $B=o(d^{1/4})$.

The crossover $L=0$ is at
$$
 \Delta_*=\frac{8}{3b}\big(\log d-\tfrac12\log B\big).
$$
Under the matching condition a displacement of order $1/B$ on either side of $\Delta_*$ gives $G=\Theta(1/d)$. Farther below it the scale is $(1+L)/d$, and above it the scale is $e^L/d$. At $\Delta=0$ this recovers $\Theta(\log d/d)$ whenever $B=o(d^{1/4}\sqrt{\log d})$. For larger $c$ relative to $m$ the upper bound still holds, and the matching guarantee here remains open.

The upper bound depends on the largest **single-site** projection across the lists. Near a tight site we can change the slope used in the smooth interpolant so the cost of approximating the other projections disappears from the threshold. The lower bound searches over many directions within each list, which supplies the factor $d$ in the cap count. The factor $B^{-1/2}$ comes from the cap probability itself.

## 1. A cap estimate

For a uniform sphere coordinate $V$ in dimension $n\asymp d$, uniformly for $x$ in a fixed compact subinterval of $(0,\infty)$,
$$
 \Pr(V>t\sqrt{d/n}\,x)\asymp B^{-1/2}e^{-bx^2}. \tag{2}
$$
Indeed at $a=t\sqrt{d/n}\,x$ one has $na^2\asymp B$ and $na^4=O(B^2/d)=o(1)$. The density is proportional to $(1-v^2)^{(n-3)/2}$ with normalizing factor of order $\sqrt n$. Integrating on $[a,a+1/(na)]$ gives the lower bound. For the upper bound insert $v/a\ge1$ and integrate from $a$ to 1. Both bounds are of order $(a\sqrt n)^{-1}e^{-na^2/2}$. For $n=d$ the same estimate holds at $tx/\sqrt{1+t^2x^2}$ since the change in the exponent is $O(B^2/d)$.

## 2. Uniform approximation with vanishing error

Use the fixed true objective
$$
 f_u(x)=Q_u(x)-4u^\top x,\qquad
 Q_u(x)=\tfrac54\|x\|^2+\tfrac34(u^\top x)^2
$$
for a unit vector $u$ uniform independently of the tape. Its minimizer is $u$ and its initial gap is 2. Put
$$
 P=I-uu^\top,\qquad h=3/2,\quad A=4t,\quad
 z=hPx/A,\quad F_z=-4h u^\top x/A^2,\quad E=h\delta/A^2=\tau^2/4 .
$$
The subscripts describe data on a list. The expression for $F_z$ can always be evaluated directly from $x,u$.

For any fixed tape put $D=\log d+b|\Delta|$, $\rho^2=C_0D/b$ with a sufficiently large absolute $C_0$, and $\chi=\rho+t+|\Delta|$. All tend to zero except $D$, which diverges. Except with probability $O(e^{-5D})$, for **each** list the distinct sites project to distinct $z$ and there exists $p\in u^\perp$ such that
$$
 \|p\|\le1+O(\chi),\qquad e_z=F_z-p^\top z,\qquad
 |e_z-e_w|\le C\chi\|z-w\| . \tag{3}
$$
In particular $F_z$ is $(1+O(\chi))$-Lipschitz on those sites.

To see this, a union bound using (2) over at most $O(2^B d^2)$ chords gives $|u^\top a|\le2t\|a\|$ on every chord $a$, outside probability $O(e^{-5D})$ since $D=o(b)$. For a given list let
$$
 K=\{v:|v^\top a|\le\rho t\|a\|\ \text{on all its chords}\}.
$$
Write $u=g/\|g\|$ with $g$ standard Gaussian and put $H=\operatorname{dist}(g,(\sqrt d/2)K)$. For each normalized chord the Gaussian threshold $\rho t\sqrt d/2$ is a sufficiently large multiple of $\sqrt{\log d}$. A union bound over $O(d^2)$ chords followed by Cauchy–Schwarz with $H\le\|g\|$ gives $\mathbb EH\le d^{-10}$. The [Gaussian Lipschitz bound](menus.md#3-the-maximum-over-a-menu) implies
$$
 \Pr(H>(1+\rho)t\sqrt d)
 \le\exp\big(-[(1+\rho)t\sqrt d-d^{-10}]^2/2\big).
$$
After a union bound over lists this is $O(e^{-5D})$ because $\rho b\gg D$. Also $\|g\|\ge(1-\rho)\sqrt d$ outside probability $\exp(-\Omega(d\rho^2))$. Thus $\operatorname{dist}(u,K)\le (1+O(\rho))t$. Set $v=\Pi_K u$, $r=u-v$, $p=-Pr/t$. Then
$$
 e_z=-\frac{4h}{A^2}\big[v^\top x+(u^\top r)u^\top x\big].
$$
The slab constraints on $v$, $\|r\|=O(t)$ and $\|Pa\|\ge(1-O(t^2))\|a\|$ on chords prove (3). This coarse estimate suffices even if the threshold excess at a single site is arbitrarily small.

## 3. The compatible objectives

Use the **same** causal reports on all lists,
$$
 a_z=\operatorname{clip}_{[-E,E]}(F_z/2),\qquad
 Y(x)=f_u(x)-(A^2/h)a_z. \tag{4}
$$
The error is at most $\delta$ and $Y(0)=0$. On a good list let
$$
 S=\max_{z\ne0}|F_z|/\|z\|,\qquad \eta=(S-\tau)_+,
$$
taking the empty maximum as zero. By (3), $S\le1+O(\chi)$ and $\eta=O(\chi)$. For $\beta\in\{0,1/8\}$ put $C_z=F_z-a_z+\beta e_z$. We claim that a function $H$ on $u^\perp$ with 1-Lipschitz gradient exists with
$$
 H(0)=0,\qquad \nabla H(0)=\sigma p,\qquad |H(z)-C_z|\le E
 \quad\text{at every site},\qquad
 \sigma=\begin{cases}4\eta,&\beta=0,\\ \sqrt\chi,&\beta=1/8.\end{cases} \tag{5}
$$
The two functions may differ. The first gradient vanishes **exactly** if $S\le\tau$.

### Interpolation criterion

Assign $p_0=\sigma p$, $E_0=0$ and $E_z=E$ at nonzero sites. It suffices to find slopes $p_z$ with
$$
 \left|C_w-C_z-\tfrac12(p_z+p_w)^\top(w-z)\right|
 \le E_z+E_w+\tfrac14\|z-w\|^2-\tfrac14\|p_z-p_w\|^2 . \tag{6}
$$
Indeed the upper and lower quadratics $C_z\pm E_z+p_z^\top(y-z)\pm\|y-z\|^2/2$ then satisfy every upper bound above every lower bound, by completing the square. Take their minimum upper bound $U$, and let $H$ be the greatest convex minorant of $U(y)+\|y\|^2/2$ minus $\|y\|^2/2$. The shifted lower quadratics are affine minorants. The convex envelope retains the second-difference upper bound $2\|a\|^2$ at increments $\pm a$ by translating any nearly minimizing convex combination by $\pm a$. Thus $H\pm\|\cdot\|^2/2$ are respectively convex and concave, giving a 1-Lipschitz gradient by mollification. The bounds agree in value and slope at zero. See also [the interpolation proof](critical.md#2-fitting-all-reports-with-two-choices-of-gradient).

Fix $\kappa=1/20$. For any slopes satisfying $\|p_z-p\|\le\kappa$ at nonzero sites, every pair of nonzero sites has slack in (6). Indeed the left side is at most
$$
 (1/2+\kappa+O(\chi))\|z-w\|
$$
by (3) and the $1/2$-Lipschitz clipping map in (4). After subtracting $\|z-w\|^2/4$, the maximum is at most $(1/2+\kappa+O(\chi))^2<2E-\kappa^2$ eventually. Only pairs against zero remain.

### The second objective

For $\beta=1/8$ use $p_z=p$ for all $z\ne0$. Write $R=\|z\|$. The left side of (6) for the pair against zero is at most
$$
 |(1-\sigma)F_z/2-a_z|+O(\chi)R
 \le\max\{|F_z|/2-E,\sigma E\}+O(\chi)R .
$$
Subtracting $R^2/4$, the first branch has supremum $O(\chi)$ by (3), and the second is at most $\sigma E+O(\chi^2)$. The right side after subtraction is at least $\sigma/2-O(\chi)$, which suffices since $\sigma=\sqrt\chi$.

### The first objective and the exact threshold

For $\beta=0$ write $s_z=\operatorname{sign}(F_z)$ and fix $\xi=10^{-4}$. Use
$$
 p_z=\begin{cases}
 (1-\kappa)p,& R\le\xi,\\
 \sigma p+s_z z,& |R-1|\le\xi\ \text{and } |F_z|/R\ge1-\xi,\\
 p,&\text{otherwise}.
 \end{cases} \tag{7}
$$
In the middle case $\|p-s_z z\|^2\le(R-1)^2+2\xi R+O(\chi)$ by (3). Thus all these slopes are within $\kappa$ of $p$ eventually.

* For $R\le\xi$, $a_z=F_z/2$. The left side of (6) is at most $(\kappa+O(\chi))R/2$ and the right side is at least $\kappa/2-\kappa^2/4-O(\chi)$.
* With $p_z=p$ the left side is at most $(|F_z|/2-E)_++O(\chi)R$. The right side is at least $R^2/4-O(\chi)$. Outside $|R-1|\le\xi$, their difference in favor of the right side is at least $\min\{R^2,(R-1)^2\}/4-O(\chi)(1+R)$, positive uniformly for $R>\xi$ eventually. Inside that interval the remaining case has $|F_z|/R<1-\xi$. The bound improves to $\min\{R^2/4,(R-1)^2/4+\xi R/2\}-O(\chi)(1+R)$.
* In the middle case of (7), $a_z=s_z E$ and (6) is exactly
$$
 0\le |F_z|-\sigma s_z p^\top z-R^2/2\le 2E .
$$
The lower bound has fixed slack. For the upper bound use $s_z p^\top z\ge1/2$ and
$$
 |F_z|-R^2/2\le S^2/2\le \tau^2/2+2\eta=2E+2\eta
$$
for large $d$, since $S\le1+o(1)$ and $\tau\to1$. The choice $\sigma=4\eta$ suffices.

This proves (5). The error $O(\chi)$ in the slope approximation never enters the last scalar threshold.

## 4. Integrating the obstruction over the lists

Let $U_*$ be the projection of $u$ onto the span of the realized list. For each $\beta$ form
$$
 \widetilde f_\beta(x)=Q_u(x)+4\beta U_*^\top x+
 (A^2/h)\big[\beta p^\top z+H(z)\big],\qquad z=hPx/A .
$$
Its axial curvature is 4 and its transverse curvature lies in $[1,4]$. The gradient at zero is $4\beta U_*+A(\beta+\sigma)p$, of norm at most $1/2+o(1)$. Strong convexity puts the minimizer in the unit ball. At a listed site $4\beta U_*^\top x=-(A^2/h)\beta F_z$. Using (5), the discrepancy from (4) is therefore at most $\delta$. Clipping (4) into the alternative's allowed intervals yields a causal error rule reproducing the path. The alternative may depend on the tape because safety holds on every run. The objective used to measure risk is still $f_u$, fixed independently of the tape.

Strong convexity and safety for $\beta=0$ imply $\|X\|\le2A\sigma\|p\|=O(t\eta)$. The alternative with $\beta=1/8$ gives $4U_*^\top X\le A(1+8\sqrt\chi)\|p\|\|X\|$. Thus
$$
 4U_*^\top X\le C t^2\eta
$$
on the good event. Unconditionally $\mathbb E u^\top X=\mathbb E U_*^\top X$ because reflection of $u$ across each selected span preserves the replies (4), the list and the output on that list. Sum this identity over the lists **before** restricting to the good event. On exceptions $4U_*^\top X\le4$. The true improvement is at most $4u^\top X$.

For any nonzero site with direction $v=x/\|x\|$ its normalized slope is
$$
 \frac{|F_z|}{\|z\|}=\frac{|u^\top v|}{t\sqrt{1-(u^\top v)^2}} .
$$
Hence (2) and the union bound over $O(d2^B)$ sites imply, uniformly for $\tau\le y\le2$,
$$
 \Pr(S>y,\ \text{good})\le
 \min\{1,C\exp[L-b(y^2-\tau^2)]\}. \tag{8}
$$
This holds for the selected list regardless of feedback. On good events $S<2$. Integrating (8) from $\tau$ to 2 and using $y^2-\tau^2\ge y-\tau$ shows
$$
 \mathbb E[\eta\,\mathbf 1_{\rm good}]
 \le C b^{-1}(1+L_+)\exp(\min\{0,L\}).
$$
The exceptional probability $O(e^{-5D})$ is $o(W)$, including when $L\to-\infty$. Averaging the improvement first over $u$ at fixed tape and then over the tape proves $G=O(W)$.

## 5. Achieving the window rate

Assume $c=o(m)$. Reserve $2N$ calls with $N=\lfloor d/8\rfloor$. For the first $j=k-2N$ calls use a Haar orthonormal frame $Q$ at radius $\sqrt c$. Let $C=I-\mathbf1\mathbf1^\top/j$, $P_0=QCQ^\top$ of rank $n=j-1$, and $g=-\nabla f(0)/4$. For the replies $Y$ use
$$
 v=-QCY/(4\sqrt c),\qquad e=v/\|v\|,
$$
with a unit fallback in the range of $P_0$. The [centered bound](bounds.md#center-the-readings-to-cancel-a-common-unknown-offset) gives $\mathbb E\|v-P_0g\|^2=O(c)$ uniformly over causal errors.

Independently of the replies given $Q$, draw $N2^B$ independent uniform unit vectors in the range of $P_0$ in $2^B$ blocks of $N$. The basis for this sampling depends only on $Q$. Let $p$ maximize $e^\top p$, put $Z=e^\top p$, and remember the index within its block. Use the winning block in its prescribed order for all $N$ opposite pairs of calls with radius $\gamma t$, where
$$
 \gamma=\sqrt{8\lambda_d/3}=\tfrac83\tau .
$$
The fixed tape leaves at most $2^B$ possible lists. The index affects only which replies the output uses. Exponential computation is allowed.

For the winning pair put
$$
 U=\frac{Y(\gamma t p)-Y(-\gamma t p)}{2\gamma t}
       +\tfrac34\gamma t+\frac{\delta}{\gamma t}.
$$
Taylor bounds on each half segment give $\nabla f(0)^\top p\le U$ on every run. Fix $\epsilon=1/4$, $\alpha=\epsilon m/8$. Return $X=\alpha t p$ if $U\le-2\alpha t$ and zero otherwise. Smoothness guarantees safety and all sites and outputs lie in the ball eventually.

### Probability of the selected event

Consider the event
$$
 \mathcal A=\{Z\ge t\sqrt{d/n}\sqrt{\tau^2+\epsilon m}\}.
$$
Conditional on the first frame and replies, $Z$ is the maximum of $N2^B$ independent sphere coordinates with a distribution independent of that history. By (2), the mean number above the threshold is of order $\exp(L-\epsilon b m)$. Since $b m=(\log 2)(1+L_+)$, independence gives
$$
 \Pr(\mathcal A)\ge c_0\exp(\min\{0,L\})
$$
for an absolute $c_0>0$. A union bound at twice the threshold shows $Z=O_{\Pr}(t)$ conditional on $\mathcal A$, including when $\Pr(\mathcal A)$ tends to zero.

### Accuracy on the selected event

It suffices to study objectives with initial gap at least $2-t^2m$. Otherwise safety alone gives a contribution at least $t^2m$ to the improvement over worst gap 2. The [initial gap inequality](bounds.md#a-single-projection-inequality) gives $\|g\|=1-O(t\sqrt m)=1-o(m)$. The Haar projection norm fluctuates by $O_{\Pr}(d^{-1/2})$ and stays bounded away from zero in probability. The estimation error costs a squared angle $O_{\Pr}(c)$ on normalization. Therefore
$$
 g^\top e=\sqrt{n/d}+o_{\Pr}(m),\qquad
 \|P_0g-(g^\top e)e\|=O_{\Pr}(\sqrt c).
$$
These statements persist under conditioning on $\mathcal A$ because the pilot history has unchanged law.

Given the history and all sampled coordinates along $e$, the winning perpendicular unit direction is uniform in the complement of $e$ within the frame range. Thus under the same conditioning
$$
 \frac{g^\top p}{t}=(g^\top e)Z/t+O_{\Pr}(\sqrt{c/B})
 \ \ge\ \tau+(\epsilon/2)m+o_{\Pr}(m).
$$
Here $\sqrt{c/B}=o(m)$ even if $Bm=1$, since $c=o(m)$ and $Bm\ge1$.

Replace $Z$ by an independent ordinary sphere coordinate of dimension $n$, preserving the perpendicular unit direction and adjusting its length. The resulting vector is uniform in the frame range given the pilot history and $\mathcal A$. It is marginally uniform in the ambient sphere since the frame retains its Haar law. Its distance from $p$ is $O_{\Pr}(t)$ under the conditional law. The function
$$
 v_0\longmapsto
 \frac{f(\gamma t v_0)-f(0)-\gamma t\nabla f(0)^\top v_0}{t^2}
$$
is $4\gamma^2$-Lipschitz on the unit ball. The difference at opposite uniform sphere directions is $O_{\Pr}(d^{-1/2})$ by symmetry and spherical Poincaré. The replacement costs $O_{\Pr}(t)=o_{\Pr}(m)$ since $t=O(c/\sqrt B)$. Consequently, allowing both reactive validation errors,
$$
 \frac Ut\le-4\frac{g^\top p}{t}
 +\frac34\gamma+\frac{2\lambda_d}{\gamma}+o_{\Pr}(m)
 =-4\frac{g^\top p}{t}+4\tau+o_{\Pr}(m)
 \le-2\epsilon m+o_{\Pr}(m).
$$
The exact identity in the middle avoids any loss of order $\Delta^2$ when $m$ is small.

With conditional probability tending to one the rule moves and achieves a true decrease at least
$$
 4\alpha t\,g^\top p-2\alpha^2t^2\ge (4-o(1))\alpha t^2 .
$$
Safety covers all other outcomes. These estimates hold for every sequence of admissible objectives and causal errors. Multiplying by the event probability gives $G\ge c_1t^2m\exp(\min\{0,L\})$ with an absolute $c_1>0$, proving (1).
