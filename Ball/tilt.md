# A hidden tilt changes the order of the critical gain

[Model](README.md) · [Feedback curve](curve.md) · [Critical interpolation and algorithm](critical.md) · [Earlier prediction argument](bayes_perceptron.md)

Use the same per-run safety requirement, $k=\lfloor d/2\rfloor$ and at most $2^B$ site lists per private tape. The output can use all real reports. Write G for 2 minus the optimal worst expected gap. Set
$$
 t^2=2B\log(2)/d,\qquad \lambda_d=\delta/t^2=8/3+\Delta,
 \qquad \delta=c/\sqrt d .
$$
Assume $c\to0$, $\Delta\to0$ and $cB\gg(\log d)^{3/2}$. There is an absolute $\kappa>0$ such that for $\Delta\ge-\kappa c/\sqrt{\log d}$,
$$
 \boxed{\log(1/G)=\Theta\!\left(\frac{cB}{\sqrt{\log d}}+B\Delta_+\right).} \tag{1}
$$
The implicit constants are absolute. In particular, at $\lambda_d=8/3$ the gain is smaller than **every fixed inverse power of d** when
$$
 d^{1/4}(\log d)^{3/4}\ll B\ll\sqrt d .
$$
At the same ratio the oversampled estimate of Sections 4–5 and [the critical upper bound](critical.md) give
$$
 G=\Theta(\log d/d)\quad\text{for }\log d\ll B\ll d^{1/4}(\log d)^{3/4}.
$$
Thus the two ranges meet in order of budget. Throughout $\log d\ll B$, $c\to0$, $\lambda_d=8/3$, including the window $B\asymp d^{1/4}(\log d)^{3/4}$, one has
$$
 \log(1/G)=\Theta\!\left(\log d+\frac{cB}{\sqrt{\log d}}\right).
$$
The precise polynomial exponent in that window and the constants in (1) remain open.

The obstruction is a clean objective whose apparent descent direction tilts with the radius. At small radii the oracle can hide a transverse component almost entirely. At larger radii the component becomes detectable on some queries. An online approximation of that component keeps the number of distinguishable site lists under control even for those queries.

## 1. A family with a changing apparent direction

Fix a small constant $\epsilon>0$ and set
$$
 \theta^2=\epsilon c/\sqrt{\log d},\qquad a=\cos\theta,\quad s=\sin\theta .
$$
Thus $B\theta^2\gg\log d$, $t=o(\theta)$, $\theta\to0$ and $B=o(\sqrt d)$. Draw a uniform unit vector v and, conditionally, a uniform unit vector w perpendicular to it. These choices precede the learner's tape. Define
$$
 u=av+sw,\qquad h=-sv+aw,\qquad P_j=I-jj^\top,\qquad
 Q_j(x)=\tfrac54\|x\|^2+\tfrac34(j^\top x)^2 .
$$
Fix a smooth function $\chi$ into $[0,1]$ equal to zero on $[0,1]$ and one on $[2,\infty)$. Choose a large fixed constant D and let
$$
 f(x)=Q_u(x)-4u^\top x
       +4\tan\theta\,(h^\top x)\chi(\|P_u x\|/(D\theta)). \tag{2}
$$
The perturbation depends only on $P_u x$. Its Hessian norm is $O(\tan\theta/(D\theta))$ by the product rule on the annulus where the cutoff varies, since $|h^\top x|\le\|P_u x\|$. Elsewhere the term is affine. Take D large enough that this norm is at most 1. The transverse curvature is then in $[3/2,7/2]$ and the axial curvature is 4. The minimizer is u, with initial gap 2. For $\|P_u x\|\ge2D\theta$ the linear part equals $-4v^\top x/a$ exactly.

In the following simulation use $m_x=v^\top x$, $l_x=w^\top x$ and $r_x=\|x\|$. Write $f(x;l)$ for (2) with $u^\top x=am_x+sl$, $h^\top x=-sm_x+al$ and $\|P_u x\|=\sqrt{[r_x^2-(am_x+sl)^2]_+}$. This formula is defined for arbitrary l. In particular $f(x;l_x)=f(x)$.

## 2. Two good events

Fix the learner's tape. We use [the approximation (4)](critical.md#1-uniform-approximation-of-all-the-site-lists) with v in place of its random direction. Set
$$
 L=3/2,\quad A=4at,\quad z=LP_v x/A,\quad
 F_z=-4aL v^\top x/A^2,\qquad E=L\delta/A^2=3\lambda_d/(32a^2).
$$
These z and $F_z$ are both multiplied by $1/a$ relative to that approximation at $T=t$. The same p and bounds therefore apply. Take $\rho^2=\eta_0\theta^2$ with a small fixed $\eta_0>0$. The proof of [the good event](critical.md#probability-of-the-event) applies without change since $B\rho^2\gg\log d$, $t^2=o(\rho^2)$ and $d\rho^4\gg B\rho^2$. In the displayed probability bound there take $R=(1+\rho^2)t\sqrt d$, $\nu=\rho^2$. Except with probability $e^{-\Omega(B\theta^2)}$, every possible list admits a p as in that estimate, in particular
$$
 \|p\|^2\le1+C\rho^2,\qquad
 |e_z-e_y|\le C\rho\|z-y\|,\qquad e_z=F_z-p^\top z .
$$
On the same event $|v^\top d'|\le2t\|d'\|$ for all chords of any list. Assume $\Delta\ge-\theta^2$, so $E\ge1/4+\theta^2/10$ eventually. This holds in (1) by choosing $\kappa\le\epsilon$.

The second event concerns only the list selected by a simulation. Fix v and the tape. Let $Z=\sqrt{d-1}\,w$ and start an auxiliary vector $b_0=0$ in $v^\perp$. For certain queries x, specified below, use $q_x=P_v x/r_x$, of norm at most one. At such a query replace the current vector b by
$$
 b'=b+jHq_x,\qquad
 j=\operatorname{trunc}[(Z-b)^\top q_x/H],\qquad H=C_H\sqrt{\log d},
$$
where truncation is toward zero and $C_H$ is a large absolute constant. Use the scalar estimate
$$
 \widehat l_x=\frac{r_x}{\sqrt{d-1}}(b^\top q_x+jH),\qquad
 |\widehat l_x-l_x|\le Hr_x/\sqrt{d-1}. \tag{3}
$$
In (3) the prediction uses b **before** the update. Other queries skip the update, recording zero. The responses in the simulation depend on w only through the signed integers j.

For any fixed $\eta>0$, except with conditional probability $e^{-\Omega_\eta(B\theta^2)}$,
$$
 |w^\top d'|\le\eta\theta t\|d'\|
 \quad\text{on every chord of the simulated list}. \tag{4}
$$
To prove this, pad to k calls with zeros. The potential $\|Z-b\|^2$ drops by at least $j^2H^2$ at each update because $j(Z-b)^\top q_x\ge j^2 H$. For any fixed correction string with $N=\sum j^2>0$, its final b is determined by v and the tape together with that string. It must satisfy
$$
 2Z^\top b\ge\|b\|^2+NH^2,\quad\text{hence}\quad
 Z^\top b/\|b\|\ge H\sqrt N .
$$
If b vanishes this string is impossible. A projection of Z on a fixed unit direction has two-sided tail at level y bounded by $C e^{-y^2/4}$ for large d, by the spherical density or Gaussian normalization. The probability of the string is at most $C e^{-NH^2/4}$. The list is also fixed by the string, so the probability of that string **and** failure of (4) is at most $C d^2 e^{-c_1\eta^2 B\theta^2}$ by projection tails on each fixed chord. Use the geometric mean of these two bounds, including the trivial first bound for $N=0$. There are at most $(2k)^N$ strings of weight N, since $j^2$ copies of a signed position can encode each nonzero j. Summing proves (4) for sufficiently large $C_H$. This argument does not condition on a random direction after choosing it using w.

## 3. Causal replies that fit a stationary alternative

Take $M=1/4-C_2\rho^2$, with the constant $C_2$ from [the interpolation construction](critical.md#2-fitting-all-reports-with-two-choices-of-gradient), increased by a fixed amount if necessary. At $r_x\le 20t$ simulate
$$
 Y(x)=Q_v(x)-4a v^\top x-(A^2/L)\operatorname{clip}_{[-M,M]}(F_z/2). \tag{5}
$$
At the first visit to $r_x>20t$ use (3) and simulate $Y(x)=f(x;\widehat l_x)$. Cache each response by site. On repeats replay the cached response, with no state update and correction integer zero. For the actual experiment clip these replies to the true allowed intervals of (2). This is causal since the state is computed from v, w and queries so far. We next show that no clipping occurs on the two good events.

For small sites the cutoff in (2) vanishes eventually. On (4), $|l_x|\le\eta\theta t r_x$, while $|m_x|\le2t r_x$. Consequently
$$
 |f(x)-(Q_v(x)-4a v^\top x)|\le C\theta^2 t^2r_x^2+4\eta\theta^2t r_x.
$$
Choose $\eta$ small enough that this is less than $(A^2/L)\theta^2/10$ for large d. The surplus $E-M$ pays for the difference.

For large sites, $H/\sqrt{d-1}=o(\theta t)$ by $B\theta^2\gg\log d$. Throughout the segment between $l_x$ and $\widehat l_x$ one has $|l|\le 2\eta\theta t r_x$ for large d, $|am_x+sl|\le3t r_x$ and $\sqrt{r_x^2-(am_x+sl)^2}\ge r_x/2$. In this range the quadratic term in $\partial_l f(x;l)$ costs $O(\theta t r_x)$. The linear derivative equals $-4s(1-\chi)$ plus the derivative through the cutoff. For $r_x\ge4D\theta$ both are zero. For $r_x<4D\theta$ the bound on the full derivative is $C_D\theta$, with the factor $r_x$ in (3) supplying another $O_D(\theta)$. Thus in all cases
$$
 r_x |\partial_l f(x;l)|\le C_D\theta^2. \tag{6}
$$
For the cutoff derivative use $|\partial_l\sqrt{r_x^2-(am_x+sl)^2}|\le 6t s$ and $|-sm_x+al|\le C\theta t r_x$. Equation (3) now bounds the error by $C_D H\theta^2/\sqrt{d-1}\le\delta/4$ on taking $\epsilon$ sufficiently small after D and $C_H$. Thus (5) and the large-site reports agree with the actual run by induction. If necessary define the simulated path off admissible histories by an extension within the prescribed menu.

It remains to show that a 1-strongly convex, 4-smooth objective minimized at zero can give **all** these replies within tolerance. Use the construction of [critical.md, Section 2](critical.md#2-fitting-all-reports-with-two-choices-of-gradient) on the selected list with
$$
 C_z=(L/A^2)[Y(x)-Q_v(x)],\qquad
 p_z=p,\quad E_z=E\quad(z\ne0),\qquad
 p_0=0,\quad E_0=0 .
$$
At small sites, $C_z=F_z-\operatorname{clip}_{[-M,M]}(F_z/2)$. Thus the pair inequalities (10) there, including pairs with zero, follow from that proof with $\sigma=0$, $\beta=0$ on choosing $\eta_0$ sufficiently small that $E\ge1/4+C_4\rho^2$.

For large sites define
$$
 W(x)=f(x)-Q_v(x)+4a v^\top x.
$$
On every chord of this list $|W(x)-W(y)|\le C_D\theta^2 t\|x-y\|$. To check it, along the chord the linear coordinates $m_x,l_x$ have Lipschitz constants $2t$ and $\eta\theta t$. The quadratic difference has derivative $O(\theta^2t^2)$ per unit length by $Q_u-Q_v=3[(am_x+sl_x)^2-m_x^2]/4$. The term $-4s l_x$ costs $O(\theta^2 t)$. In the cutoff term $-s m_x+a l_x$ has slope $O(\theta t)$. Estimate the cutoff product by subtracting its two endpoint values. If the cutoff values differ, at least one endpoint has $\|P_u x\|\le 2D\theta$, hence $r_x\le4D\theta$ by the endpoint projection bounds. Use that endpoint as multiplier in the cutoff difference. Its $|-s m_x+a l_x|$ is $O_D(\theta^2t)$, the cutoff is $O(1/(D\theta))$-Lipschitz and the prefactor $4\tan\theta$ is $O(\theta)$. The remaining difference of the linear factors costs $O(\theta^2t)\|x-y\|$ whether or not the cutoff values differ. This proves the chord bound, also for a chord to zero.

Thus at a large site $C_z=F_z+W_z+e'_z$, where $W_z=LW(x)/A^2$ has Lipschitz constant $O_D(\theta^2)$ on projected sites and $|e'_z|\le E/4$. To combine the two types of sites define $W_z$ by the same formula on small sites and absorb it there in the residual. On small sites $|W_z|\le O(\theta^2)$ from the check of (5). For two nonzero sites with at least one large, the left side of [the pair inequality (10)](critical.md#2-fitting-all-reports-with-two-choices-of-gradient) is therefore at most
$$
 (C\rho+O_D(\theta^2))\|z-y\|+M+E/4+O(\theta^2)
$$
for large d. This is below $2E+\|z-y\|^2/4$ since $E,M\to1/4$. For a pair of zero and a large site, $\|z\|\ge 7$ eventually. Then
$$
 |C_z-p^\top z/2|\le (1/2+o(1))\|z\|+E/4
 \le E+\|z\|^2/4-\|p\|^2/4 .
$$
All interpolation inequalities now hold. The resulting function $H_0$ on $v^\perp$ has 1-Lipschitz gradient, zero value and gradient at zero and site errors at most E. Hence
$$
 \widetilde f(x)=Q_v(x)+(A^2/L)H_0(LP_v x/A)
$$
is admissible and minimizes at zero. Its oracle can clip the causal simulated rule to its own intervals, reproducing the selected path. Every-run safety forces $X=0$. Averaging over the fixed input distribution and the independent learner's tape gives
$$
 G\le \exp[-\Omega(B\theta^2)].
$$
The bound on the ordinary critical upper tail in [critical.md, Section 4](critical.md#4-above-the-transition) supplies the additional $B\Delta_+$ term in (1) when $\Delta\gg (\log d)/B$. When $\Delta_+=O(c/\sqrt{\log d})$ it is already covered here.

## 4. Oversampling a smaller random subspace

The matching algorithm uses the same directional search and validation as [critical.md, Section 5](critical.md#5-selecting-a-list-with-several-validation-pairs). Its first batch is different. Write
$$
 r=c/\sqrt{\log d},\qquad q=(\log d)/B,
 \qquad n=\lfloor d^{7/8}\rfloor,\qquad h=\sqrt r .
$$
Here r is a scalar error scale independent of the notation $r_x$ above. In this section only, h denotes the query radius. We allow $\log d\ll B$, $c\to0$ and $\Delta\to0$, so $r\asymp B/(\sqrt d\sqrt{\log d})$.

Draw a private rank n Haar projector P and $m=\lfloor d/8\rfloor$ independent uniform unit directions $D_i$ in its range given P. Query both $\pm hD_i$ and put
$$
 y_i=-[Y(hD_i)-Y(-hD_i)]/(8h),\qquad g=-\nabla f(0)/4.
$$
Take v in the range of P minimizing the maximum absolute residual $|v^\top D_i-y_i|$, breaking ties by smallest norm. This is a convex fitting problem. With probability tending to one, uniformly over all clean objectives and admissible errors,
$$
 \boxed{\|v-Pg\|\le C\sqrt{n/d}\sqrt r .} \tag{7}
$$

To prove (7), the clean remainder $-[f(hD)-f(-hD)]/(8h)-g^\top D$ is odd and h-Lipschitz on the unit ball by smoothness. Each $D_i$ is marginally uniform on the ambient sphere. Thus all clean remainders have magnitude at most $C h\sqrt{\log d/d}$ with probability tending to one by a union bound. For example the cone over the nonpositive set of this remainder has Gaussian measure at least $1/2$. A standard Gaussian is at distance $O(\sqrt{\log d})$ from that cone except with probability $O(d^{-3})$ by [Gaussian concentration](menus.md#3-the-maximum-over-a-menu). The mean distance is at most $\sqrt{2\log 2}$ by conditioning the Gaussian on the cone and applying [Gaussian transport](chords.md#1-the-short-proof). Normalizing vectors of length at least $\sqrt d/2$ gives the stated bound on the positive part, and oddness controls the negative part. The two report errors cost at most $c/(4h\sqrt d)$, also of order $h\sqrt{\log d/d}$.

On the other hand, **within the smaller subspace**, with probability tending to one,
$$
 \min_{w\in\operatorname{range}P,\ \|w\|=1}\max_i |w^\top D_i|
 \ge x:=\tfrac1{10}\sqrt{\log d/n}.
$$
Indeed take an x-net with at most $(3/x)^n$ members. For any member a single direction has projection larger than $2x$ with probability at least $d^{-1/20}$ eventually by the [sphere cap estimate](codebook.md#2-the-effective-sampling-fraction). Since $m d^{-1/20}\gg n\log d$, independence given P and a union bound cover the net. The estimate for every w follows by the triangle inequality. Comparing the fitted residual with the residual at $Pg$ and dividing twice the latter bound by x proves (7). The distinction between dimension d in the clean-error bound and n in the coverage bound is essential.

## 5. Reaching the critical rates

Use the remaining calls to validate one block of $N=\lfloor(k-2m)/2\rfloor$ direction pairs. In the range of P draw $2^B N$ fresh independent uniform unit directions grouped into predetermined blocks of size N. Let $e=v/\|v\|$ with a unit fallback in the subspace. Choose p maximizing $Z_{\max}=p^\top e$ and query every pair $\pm\gamma t$ times each direction in its block, in fixed order, with $\gamma=8/3$. This gives at most $2^B$ site lists. The search can require exponential computation. Form
$$
 U=\frac{Y(\gamma t p)-Y(-\gamma t p)}{2\gamma t}
         +\frac34\gamma t+\frac{\delta}{\gamma t}.
$$
For a predetermined $\alpha>0$ return $X=\alpha t p$ if $U\le-2\alpha t$, otherwise zero. As in [the critical validation rule](critical.md#5-selecting-a-list-with-several-validation-pairs), the opposite half-segment curvature bounds imply $\nabla f(0)^\top p\le U$, certifying safety.

Let $M_*$ denote any scale tending to zero with $M_*\ge\max(q,r)$ up to an absolute factor. Write
$$
 T_*=t\sqrt{d/n}=\sqrt{2b/n},\qquad b=B\log2.
$$
Uniformly in the stated regime,
$$
 n^{-1/2}=o(M_*),\qquad T_*=o(M_*),\qquad
 B^2/n=o(BM_*),\qquad \sqrt{r/B}=o(M_*). \tag{8}
$$
For the second estimate, $q$ decreases and r is comparable to $B/(\sqrt d\sqrt{\log d})$. The ratio of $T_*$ to their maximum is largest up to constants near $B=d^{1/4}(\log d)^{3/4}$, where it is $O(d^{-1/16}(\log d)^{1/8})$. The first and third follow from the second and the fourth uses $BM_*\gtrsim\log d$.

It suffices to study starting gaps at least $2-t^2M_*$ by safety. As in [the critical calculation](critical.md#accuracy-at-a-shrinking-margin), this gives $\|g\|=1-o(M_*)$. The relative fluctuations of $\|Pg\|$ are $O_{\Pr}(n^{-1/2})$. Normalization in (7) therefore gives
$$
 g^\top e/\sqrt{n/d}\ge1-Cr-o_{\Pr}(M_*).
$$
This estimate persists conditional on any event involving only $Z_{\max}$, since its conditional law is independent of the first history. Given the winning cosine, the normalized perpendicular component is uniform in the span orthogonal to e inside the measured subspace. By (7) its dot product with g after division by t is $O_{\Pr}(\sqrt{r/B})=o_{\Pr}(M_*)$. As long as $Z_{\max}=O_{\Pr}(T_*)$ under the conditioning,
$$
 \frac{g^\top p}{t}\ge(1-Cr)\frac{Z_{\max}}{T_*}-o_{\Pr}(M_*),
 \qquad
 \frac Ut\le-4\frac{g^\top p}{t}+4+3\Delta/4+o_{\Pr}(M_*). \tag{9}
$$
For the second inequality replace the winning cosine by an independent ordinary sphere coordinate keeping the perpendicular unit vector. The replacement is marginally uniform in the ambient space, even under this conditioning, and at distance $O_{\Pr}(T_*)=o_{\Pr}(M_*)$ from p. The normalized clean Taylor remainder has bounded Lipschitz constant, so coupling and spherical Poincaré give the asserted accuracy, as in [the secant calculation](codebook.md#4-opposite-probes-near-the-noise-threshold).

For $x/T_*\to1$, the log probability of a single coordinate exceeding x is
$$
 -nx^2/2-\tfrac12\log B+O(1+B^2/n) \tag{10}
$$
by the two-sided cap estimate. We now apply (8)–(10) in three cases.

**Exact equality and its neighborhood.** Set $M_*=q+r+\Delta_+$, so $BM_*\ge\log d$. Condition on $Z_{\max}\ge(1+C'M_*)T_*$ with an absolute $C'$ larger than $C+3$ in (9). This event has probability at least $e^{-O(BM_*)}$ by (10) and independence. Testing twice the threshold gives $Z_{\max}=O_{\Pr}(T_*)$ conditionally. Thus with conditional probability tending to one $g^\top p/t\ge1+2M_*$ and $U/t\le-2M_*$. Take $\alpha=M_*$. The true decrease on that event is at least $t^2 M_*$ by smoothness. Since $|\log(t^2 M_*)|=O(\log d)$, this gives $G\ge e^{-O(BM_*)}$ and finishes (1). At $\Delta=0$ and $Br=O(\log d)$ this lower bound and [the critical upper bound](critical.md) $G=O(\log d/d)$ give $\log(1/G)=\Theta(\log d)$. Together with (1), this proves the stated all-budget logarithmic order by subsequences.

**The smaller-budget side and the approach from below.** If $\Delta\le q/2$ and $r=o(q+(-\Delta)_+)$, set $M_*=q+(-\Delta)_+$. Use the lower threshold $(1+q/4-C''B/n)T_*$ with a sufficiently large absolute $C''$ to absorb the $O(B^2/n)$ remainder in (10). By (10) and $\log B\le(\log d)/2$, the expected count among $2^B N$ candidates diverges since $(\log 2)/2+1/4<1$. Independence gives at least one success with probability tending to one, and testing twice the threshold proves $Z_{\max}=O_{\Pr}(T_*)$. The correction $C''B/n$ is $o(M_*)$ by (8), so $Z_{\max}/T_*\ge1+q/4-o_{\Pr}(M_*)$. By (9) this gives $U/t\le-5M_*/8+o_{\Pr}(M_*)$. Set $\alpha=M_*/8$. With probability tending to one the true decrease is at least $(4-o(1))\alpha t^2$. Together with [the critical upper bound](critical.md), this proves (11) below.

**Approach from above.** For $\Delta\gg\max(q,r)$ put $M_*=\Delta$ and condition on $Z_{\max}\ge\sqrt{1+(3/8+\epsilon')\Delta}\,T_*$ for any fixed small $\epsilon'>0$. As $\log d=o(B\Delta)$ and $B^2/n=o(B\Delta)$, the log probability is $-(3/8+\epsilon')b\Delta+o(b\Delta)$ by (10). Equation (9) gives $U/t\le-2\epsilon'\Delta+o_{\Pr}(\Delta)$. Take $\alpha=\epsilon'\Delta/4$ to obtain decrease at least $\alpha t^2$ with conditional probability tending to one. Sending $\epsilon'\downarrow0$ and using the [upper bound above the transition](critical.md#4-above-the-transition) yields (12).

In summary, for $\log d\ll B$, $c\to0$ and $\Delta\to0$,
$$
 G=\Theta\!\left(t^2[q+(-\Delta)_+]\right)
 \quad\text{if }\Delta\le q/2,\quad r=o(q+(-\Delta)_+), \tag{11}
$$
$$
 \log G\sim-(3/8)B\log(2)\Delta
 \quad\text{if }\Delta\gg\max(q,r). \tag{12}
$$

## 6. Transfer to the narrower window

The [window bound](window.md) identifies the polynomial factors in the transition. Keep $\log d\ll B$, $c\to0$ and $\Delta\to0$. In its notation let
$$
 \tau^2=3\lambda_d/8,\quad
 L_w=\log d-\tfrac12\log B-\tfrac38 b\Delta,\quad
 m_w=(1+(L_w)_+)/B .
$$
The fit in Section 4 extends the matching range to
$$
 \boxed{G=\Theta\left(\frac{1+(L_w)_+}{d}\exp(\min(0,L_w))\right)
 \quad\text{if }r\le K/B+o(m_w)} \tag{13}
$$
for any fixed $K\ge0$, with constants allowed to depend on K. In particular this covers the entire transition when $B=O(d^{1/4}(\log d)^{1/4})$.

The upper bound is unchanged from [window.md](window.md). For the lower bound use Section 5 with $\gamma=8\tau/3$. The quantity $m_w$ dominates $\max(1/B,r)$ up to a fixed factor. The ratio of $T_*$ to that maximum is largest up to constants near $B=d^{1/4}(\log d)^{1/4}$ and is $O(d^{-1/16}(\log d)^{3/8})$ there. Thus $T_*, n^{-1/2}=o(m_w)$ and $B^2/n=o(Bm_w)$.

For a large fixed constant $K'$ condition on
$$
 Z_{\max}\ge T_*\sqrt{\tau^2+m_w/4+K'/B}.
$$
By (10) the log expected count of successes is
$$
 L_w-(\log2)(1+(L_w)_+)/4-K'\log 2+O(1)+o(1+(L_w)_+).
$$
Independence gives event probability at least a constant times $\exp(\min(0,L_w))$, and $Z_{\max}=O_{\Pr}(T_*)$ conditionally by a union bound at twice the threshold.

For initial gaps at least $2-t^2m_w$, the proof of (9) gives $g^\top e/\sqrt{n/d}\ge1-CK/B-o_{\Pr}(m_w)$ on this event. The perpendicular contribution to $g^\top p$ is nonnegative with conditional probability at least one half by symmetry. Choosing $K'>4CK+1$ and expanding the threshold then gives
$$
 g^\top p/t\ge\tau+m_w/8-o_{\Pr}(m_w)
$$
on a subset of conditional probability at least $1/2-o(1)$. The clean secant error is $o_{\Pr}(m_w)$ on the full conditioning event by the same coupling as in (9). Since $3\gamma/4+2\lambda_d/\gamma=4\tau$ exactly, $U/t\le-m_w/2+o_{\Pr}(m_w)$ on the subset. Thus $\alpha=m_w/16$ gives a decrease of order at least $t^2m_w$ with conditional probability bounded below. Safety on all other outcomes proves (13).
