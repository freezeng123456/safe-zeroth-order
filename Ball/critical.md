# How much remains at the feedback threshold?

[Model](README.md) · [Feedback curve](curve.md) · [Exponential rate](exponent.md) · [Every-run safety](safety.md)

Use $k=\lfloor d/2\rfloor$ with at most $2^B$ site lists for each fixed private tape. The output may use every real reply and must satisfy $f(X)\le f(0)$ on every run. Let G be 2 minus the optimal worst expected gap. Put
$$
 b=B\log 2,\qquad t^2=2b/d,\qquad
 \lambda_d=\frac{c}{\sqrt d\,t^2},\qquad
 \Delta=\lambda_d-8/3,\qquad q=\frac{\log d}{B}.
$$
Suppose $\log d\ll B$, $c\to0$, $\Delta\to0$. In particular $B=o(\sqrt d)$ and $t^2=o(q)$.

* Uniformly in this regime,
$$
 G=O\big(t^2[q+(-\Delta)_+]\big). \tag{1}
$$
* If $\Delta\le q/2$ and $c=o(q+(-\Delta)_+)$, the reverse bound holds up to an absolute factor.
* In particular, at **exact equality** $\delta=(8/3)t^2$,
$$
 \boxed{G=\Theta(\log d/d)\quad\text{if }\log d\ll B\ll d^{1/4}\sqrt{\log d}.} \tag{2}
$$
* If $\Delta\gg q$ and $c=o(\Delta)$, then
$$
 \boxed{\log G=-(3/8+o(1))b\Delta.} \tag{3}
$$
The upper bound on $\log G$ in (3) holds without the extra assumption $c=o(\Delta)$. These results leave open the full transition at positive $\Delta$ comparable to q and the attainable gains for larger c within the critical regime.

The upper bound uses a smooth interpolant built between two families of quadratic functions. A special choice of projection recovers a squared error in the interpolation tolerance even though the projected directional slopes are only accurate to order $\sqrt q$. For the lower bound, the algorithm can validate many directions on a single list. The remembered index of the best direction influences the output without selecting a new list.

## 1. Uniform approximation of all the site lists

Let u be a uniform unit vector, $P=I-uu^\top$, $L=3/2$, and choose a scale $T\sim t$. Set $A=4T$. For a site x in a list including zero, write
$$
 z=LPx/A,\qquad F_z=-4L u^\top x/A^2 .
$$
Take $\rho^2=C_0 q$ with $C_0$ a sufficiently large absolute constant. In particular $T^2=o(\rho^2)$. A good event will give, for every list on a fixed tape, a vector $p\in u^\perp$ with
$$
 \begin{split}
 \|p\|^2&\le1+C\rho^2,\qquad e_z=F_z-p^\top z,\\
 |e_z-e_y|&\le C\rho\|z-y\|,\\
 |e_z|&\le C\rho\|z\|\sqrt{1+C_1\rho^2-|F_z|/\|z\|}\quad(z\ne0).
 \end{split} \tag{4}
$$
Here and below C can change between occurrences. For $T=t$ the good event has probability at least $1-d^{-6}$. Section 4 will vary T and use the same construction with a different tail probability.

### Probability of the event

Represent $u=g/\|g\|$ with g standard Gaussian. For each list consider every span of two of its sites, and every one-dimensional span S of a nonzero site. For S write Q for projection onto $S^\perp$ and let $\mathcal D$ be all chords of the list. Define
$$
 K=\{v\in S^\perp:\ |v^\top Qd'|\le\rho T\|Qd'\|
              \text{ for }d'\in\mathcal D\}.
$$
The required event bounds all pair-span projection norms of u and all distances $\operatorname{dist}(u,K/2)$ by $T(1+O(\rho^2))$. Include singleton spans when a list has only one nonzero site. All-zero lists need no estimate.

For $K_g=(\sqrt d/4)K$, let $H=\operatorname{dist}(Qg,K_g)$. The threshold on each Gaussian chord projection is $\rho T\sqrt d/4$, a sufficiently large multiple of $\sqrt{\log d}$. The union bound over $O(d^2)$ chords and Cauchy–Schwarz with $H\le\|g\|$ give $\mathbb EH\le d^{-12}$ for large enough $C_0$. The [Gaussian distance concentration bound](menus.md#3-the-maximum-over-a-menu) gives
$$
 \Pr(H>x)\le\exp[-(x-d^{-12})_+^2/2].
$$
The full squared distance from g to $K_g$ equals $Z^2+H^2$ for an independent standard normal Z. For $1\le R\le\sqrt d$,
$$
 \Pr(\operatorname{dist}(g,K_g)>R)\le C(1+R)e^{-R^2/2}. \tag{5}
$$
Indeed integrate the bound at $\sqrt{R^2-Z^2}$ over $|Z|\le R$ against the normal density and add the tail of Z. This keeps the exponent to an additive $O(\log d)$, which would be lost by centering the entire distance at its mean. The same bound holds for a Gaussian projection onto a fixed span of dimension at most two.

For any $0<\nu<1/2$, except on a set of probability at most
$$
 e^{-c_*d\nu^2}+C 2^B d^2(1+R)e^{-R^2/2}, \tag{6}
$$
all the desired projections and distances for u are at most $R/[(1-\nu)\sqrt d]$. Indeed $\|g\|\ge(1-\nu)\sqrt d$ outside the first exceptional set by the chi-square tail, and then $K_g/\|g\|\subset K/2$. For $T=t$ take $\nu=\rho^2$ and $R=(1+\rho^2)t\sqrt d$. The bound in (6) is at most $d^{-6}$ by enlarging $C_0$, since $d q^2\gg\log d$ and $bq=(\log 2)\log d$.

### Choosing the approximating slope

In a fixed list select a nonzero anchor $x_*$ maximizing $|u^\top x|/\|x\|$. Use $S=\operatorname{span}(x_*)$ in the preceding construction. Set
$$
 v=\Pi_K u,\quad v'=\Pi_{K/2}u,\quad r=u-v,\quad r'=u-v',\quad p=-Pr/T.
$$
Both residual norms are at most $T(1+O(\rho^2))$. Since $0,2v'\in K$, the projection inequality gives
$$
 \|r\|^2\le u^\top r\le2r^\top r'-\|r\|^2\le\|r'\|^2. \tag{7}
$$
All chords satisfy $|u^\top d'|\le T(1+O(\rho^2))\|d'\|$ by the pair-span bound, so projection by P preserves chord lengths up to a relative $O(T^2)$ and distinct sites remain distinct. Direct subtraction gives
$$
 e_z=-\frac{4L}{A^2}\left[v^\top x+(u^\top r)u^\top x\right].
$$
The slab condition for v and (7) prove the first two estimates of (4). They also show
$$
 |e_z|\le C\|z\|\left[\rho\|Qx\|/\|x\|+T^2\right].
$$
For the last estimate in (4), project $u/T$ onto the span of $x,x_*$ and call this projection w. Choose signs on the two normalized sites making their dot products with w nonnegative. Both products are at least $|u^\top x|/(T\|x\|)\ge |F_z|/\|z\|-O(T^2)$ by the anchor choice. Since $\|w\|^2\le1+O(\rho^2)$, both signed unit sites are within $C\sqrt{1+C_1\rho^2-|F_z|/\|z\|}$ of w. The same bound up to a constant holds for $\|Qx\|/\|x\|$. Choose $C_1$ large enough that the quantity under the square root is at least $\rho^2$, absorbing $T^2$ as well. This proves (4).

## 2. Fitting all reports with two choices of gradient

Use the fixed true objective
$$
 f_u(x)=Q_u(x)-4u^\top x,\qquad Q_u(x)=\tfrac54\|x\|^2+\tfrac34(u^\top x)^2 .
$$
Its minimizer is u and the starting gap is 2. Let
$$
 E=L\delta/A^2,\quad m=\rho^2+(1/4-E)_+,\quad
 M=1/4-C_2m,\quad a_z=\operatorname{clip}_{[-M,M]}(F_z/2).
$$
We use $E\to1/4$, so $0<M\le E$ eventually for any fixed $C_2\ge1$. The common causal report is
$$
 Y(x)=f_u(x)-(A^2/L)a_z . \tag{8}
$$
Here $F_z$ in the rule is calculated directly from x and u, with no dependence on the list or the good event. The report is zero at zero.

For $\beta\in\{0,1/8\}$, define the normalized target values
$$
 C_z=F_z-a_z+\beta e_z .
$$
We will construct a function H on $u^\perp$ with 1-Lipschitz gradient such that
$$
 H(0)=0,\qquad \nabla H(0)=\sigma p,\qquad |H(z)-C_z|\le E. \tag{9}
$$
One can take $\sigma=C_3m$. If $E\ge1/4+C_4\rho^2$ one can instead take $\sigma=0$. All constants below are absolute.

Assign slope $p_z=p$ and tolerance $E_z=E$ at every nonzero projected site, and $p_0=\sigma p$, $E_0=0$. Form the upper and lower quadratic functions
$$
 U_z(y)=C_z+E_z+p_z^\top(y-z)+\|y-z\|^2/2,\qquad
 V_z(y)=C_z-E_z+p_z^\top(y-z)-\|y-z\|^2/2 .
$$
Completing the square shows $U_z\ge V_w$ everywhere for every ordered pair if and only if
$$
 \left|C_w-C_z-(p_z+p_w)^\top(w-z)/2\right|
 \le E_z+E_w+\|z-w\|^2/4-\|p_z-p_w\|^2/4 . \tag{10}
$$
For two nonzero sites the left side is at most $2M+C\rho\|z-w\|$ by (4). Choose $C_2$ sufficiently large, absorbing the linear term into $\|z-w\|^2/4+O(\rho^2)$.

For a pair with zero let $r_z=\|z\|>0$ and $D_z=1+C_1\rho^2-|F_z|/r_z$. The left side is at most
$$
 \left|(1-\sigma)F_z/2-a_z\right|+C\rho\sqrt{D_z}\,r_z
 \le\max\{|F_z|/2-M,\ \sigma M\}+C\rho\sqrt{D_z}\,r_z
$$
for $0\le\sigma\le1$. In the first branch use $C\rho\sqrt{D_z}\le D_z/2+C'\rho^2$ to bound the expression minus $r_z^2/4$ by
$$
 (1+C''\rho^2)r_z/2-M-r_z^2/4\le C'''m.
$$
In the second branch $D_z$ is bounded above, so the corresponding bound is $\sigma/4+O(\rho^2)$. Thus the left side of (10) minus $r_z^2/4$ is at most $\sigma/4+O(m)$. The right side minus $r_z^2/4$ is at least
$$
 E-1/4+\sigma/2-\sigma^2/4-O(\rho^2).
$$
After fixing $C_2$, take $C_3$ sufficiently large and d large, or take $\sigma=0$ under the stated surplus with sufficiently large $C_4$. This proves (10).

For completeness put $U=\min_z U_z$ and let
$$
 H(y)=\operatorname{conv}\big[U(\cdot)+\|\cdot\|^2/2\big](y)-\|y\|^2/2
$$
where $\operatorname{conv}$ is the greatest convex minorant. Each $V_z(y)+\|y\|^2/2$ is an affine minorant, so $V_z\le H\le U_z$ for all z. This gives the values and the slope at zero in (9). The function inside the convex envelope becomes concave after subtracting $\|y\|^2$, as a minimum of affine functions. The envelope inherits the same second difference upper bound $2\|h\|^2$ at increments $\pm h$ by translating any nearly minimizing convex combination of points for y by $\pm h$ and passing to the infimum. Consequently $H+\|\cdot\|^2/2$ is convex and $H-\|\cdot\|^2/2$ is concave. These imply a 1-Lipschitz gradient, for example by mollification. This completes the construction.

## 3. Why the two alternatives imply (1)

For the realized list let $U_*=\Pi_{\operatorname{span(list)}}u$ and use the alternative
$$
 \widetilde f_\beta(x)=Q_u(x)+4\beta U_*^\top x
            +(A^2/L)\left[\beta p^\top z+H(z)\right],
 \qquad z=LPx/A .
$$
The axial curvature is 4 and the transverse curvature is between 1 and 4 by (9). Its gradient at zero is $4\beta U_*+A(\beta+\sigma)p$, of norm at most $1/2+o(1)$, so the unconstrained minimizer is in the unit ball. At listed sites $4\beta U_*^\top x=-(A^2/L)\beta F_z$. Thus (9) places the alternative within $\delta$ of (8), including at zero. Clipping (8) to its allowed intervals gives a causal error rule reproducing the list. Safety is required for every run, so both witnesses apply even when selected after fixing the tape.

Strong convexity and safety for $\beta=0$ give
$$
 \|X\|\le2A\sigma\|p\|.
$$
Using $\beta=1/8$ gives
$$
 4U_*^\top X\le A(1+8\sigma)\|p\|\|X\|.
$$
Reflection of u across the selected list's span preserves (8) at every listed site. Therefore $\mathbb E u^\top X=\mathbb E U_*^\top X$ before any conditioning on the good event, as in [the menu argument](menus.md#2-a-compatible-alternative-for-each-list). On the good event $4U_*^\top X=O(T^2\sigma)$ as an upper bound. On exceptions use $4U_*^\top X\le4$. Since the true improvement is at most $4u^\top X$, averaging over the independent u and tape proves (1) by taking $T=t$, $E=3\lambda_d/32$, $\sigma=C_3m$.

## 4. Above the transition

Assume $\Delta\gg q$. For any fixed small $\epsilon>0$, choose
$$
 T=t\sqrt{1+(3/8-\epsilon)\Delta},\qquad
 \nu=\epsilon^2\Delta,\qquad R=(1-\nu)T\sqrt d .
$$
Then $E=(1/4)(1+3\Delta/8)/[1+(3/8-\epsilon)\Delta]\ge1/4+C_4\rho^2$ eventually. On the event of Section 1, all projection and distance bounds hold with T itself, so (9) admits $\sigma=0$ and safety forces $X=0$. By (6) and the actual initial gap 2,
$$
 G\le2e^{-c_*d\nu^2}+C2^B d^2(1+R)e^{-R^2/2}.
$$
Here $d\Delta^2\gg B\Delta$ and $\log d=o(B\Delta)$. Taking logs and letting $\epsilon\downarrow0$ proves the upper bound in (3).

## 5. Selecting a list with several validation pairs

For both lower bounds, reserve $2N$ calls where $N=\lfloor d/8\rfloor$. Use the other $k-2N$ calls for the [centered projection estimate](bounds.md#center-the-readings-to-cancel-a-common-unknown-offset) at radius $\sqrt c$. Write $g=-\nabla f(0)/4$, let $P_0$ be the rank $n=k-2N-1$ centered Haar projector, $v=-QCY/(4\sqrt c)$ the estimate of $P_0g$, and e its unit direction with a unit fallback in the range. Thus $\mathbb E\|v-P_0g\|^2=O(c)$.

In the range of $P_0$ privately sample $2^B N$ independent uniform unit directions in fixed blocks of size N, independently of the reports given the frame. Use coordinates chosen from the frame alone, with no dependence on e, so each private tape fixes the bank for all possible replies. Let p maximize $e^\top p$ and remember its position. Use every direction of the winning block, in its predetermined order, for two validation queries at $\pm\gamma t$ times that direction, with $\gamma=8/3$. Only the reports for p are needed. The identity of the block selects the list, so there are at most $2^B$ lists although the effective search includes $2^B N$ directions. This construction permits exponential computation.

For the two replies in direction p form
$$
 U=\frac{Y(\gamma t p)-Y(-\gamma t p)}{2\gamma t}
       +\frac34\gamma t+\frac{\delta}{\gamma t}.
$$
Taylor bounds on the two half-segments give $\nabla f(0)^\top p\le U$ on every run. For a prescribed small $\alpha>0$ return $X=\alpha t p$ if $U\le-2\alpha t$, otherwise zero. This guarantees safety by smoothness, including when the adversary detects the winning block.

### Accuracy at a shrinking margin

In the first lower bound put $m_*=q+(-\Delta)_+$ and in (3) put $m_*=\Delta$. In both cases $m_*\ge q$ eventually, $m_*\to0$ and we assume $c=o(m_*)$. It suffices to study objectives of starting gap at least $2-t^2m_*$, since safety already gives at least $t^2m_*$ in the minimax comparison otherwise. Then $\|g\|=1-O(t\sqrt{m_*})=1-o(m_*)$ by the [starting gap inequality](bounds.md#a-single-projection-inequality). The projection variance and the squared angle estimate give
$$
 g^\top e=\sqrt{n/d}+o_{\Pr}(m_*),\qquad
 \|P_0g-(g^\top e)e\|=O_{\Pr}(\sqrt c).
$$
Indeed $\|P_0g\|$ stays bounded away from zero in probability, its fluctuations are $O_{\Pr}(d^{-1/2})$, and normalization incurs squared angle $O_{\Pr}(c)$.

Write $Z=e^\top p$. Conditional on the frame and first replies, the law of Z is the same maximum of $2^B N$ sphere coordinates for every history. All the preceding estimates thus persist conditional on an event depending only on Z, even a rare one. Given Z the perpendicular unit component of p is uniform orthogonal to e in the probed span. Consequently
$$
 g^\top p/t=(g^\top e)Z/t+O_{\Pr}(\sqrt{c/B})
            =(g^\top e)Z/t+o_{\Pr}(m_*). \tag{11}
$$
Here $Bm_*\gg1$. On events below $Z=O_{\Pr}(t)$ conditionally. Replacing Z by an ordinary independent sphere coordinate while keeping the perpendicular direction gives a marginally uniform ambient sphere vector W under the conditional law, at distance $O_{\Pr}(t)$ from p. This uses the unchanged Haar law of the first frame. The Taylor remainder
$$
 v_0\mapsto [f(\gamma t v_0)-f(0)-\gamma t\nabla f(0)^\top v_0]/t^2
$$
is $4\gamma^2$-Lipschitz on the unit ball. Its difference at $\pm W$ is $O_{\Pr}(d^{-1/2})$ by spherical Poincaré and symmetry. The coupling costs $O_{\Pr}(t)=o_{\Pr}(m_*)$ since $t=O(c/\sqrt B)$ here. Accounting for all errors yields
$$
 U/t\le -4 g^\top p/t+4+3\Delta/4+o_{\Pr}(m_*). \tag{12}
$$

### At and below the transition

Take $\Delta\le q/2$. With probability tending to one,
$$
 Z\ge(1+q/4)t\sqrt{d/n},\qquad Z=O_{\Pr}(t).
$$
For a single coordinate at the displayed threshold x, the [cap estimate](codebook.md#2-the-effective-sampling-fraction) gives log probability
$$
 -nx^2/2-\tfrac12\log B+O(1)
 =-b-\tfrac12(\log2)\log d-\tfrac12\log B+o(\log d)
$$
since $nx^4=O(B^2/d)=o(1)$. Multiplying the probability by $2^B N$ gives a divergent expected count because $\log B\le(\log d)/2$ eventually. Independence gives the lower threshold and a union bound at twice the threshold gives the upper estimate.

By (11) and (12), $U/t\le-q+3\Delta/4+o_{\Pr}(m_*)\le-5m_*/8+o_{\Pr}(m_*)$. Take $\alpha=m_*/8$. With probability tending to one the rule moves and the true decrease is at least $4\alpha t g^\top p-2\alpha^2t^2\ge(4-o(1))\alpha t^2$. Safety covers all other runs. This proves the matching order in (1) and in particular (2).

### Slightly above the transition

Suppose $\Delta\gg q$ and $c=o(\Delta)$. For fixed small $\epsilon>0$ condition on
$$
 Z\ge t\sqrt{d/n}\sqrt{1+(3/8+\epsilon)\Delta}.
$$
The same cap estimate and independence give this event log probability $-(3/8+\epsilon)b\Delta+o(b\Delta)$ since $\log d=o(b\Delta)$. Conditionally $Z=O_{\Pr}(t)$ by testing twice the threshold. Equations (11) and (12) imply $U/t\le-2\epsilon\Delta+o_{\Pr}(\Delta)$. Take $\alpha=\epsilon\Delta/4$. The true decrease on this event with conditional probability tending to one is at least $(4-o(1))\alpha t^2$. Its logarithmic cost is only $O(\log d)=o(b\Delta)$. Applying safety elsewhere and sending $\epsilon\downarrow0$ proves the lower bound in (3).
