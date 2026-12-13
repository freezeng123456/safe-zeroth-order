# Direct improvement from an inner simplex

A 62-reading simplex at radius .16 followed by the [two-read ray](../../ray.md) has **worst expected gap below $(1-.000051)D$** on the two families below. The policy is safe per run on the entire class. The [fixed-design obstruction](../../double_cone.md) applies to this same score set. It bounds the savings of fixed designs by $.0000073D$ under per-run safety and $.000044D$ under stationary safety in expectation. This proves strict separation on the restricted score set. The full score class remains open.

The proof uses actual contrast on the proposed direction. On one member, [a separate statistical check](README.md) found no .60 cosine hits in 40,000 draws. The theorem is independent of that calculation.

[Rational checker](gain_check.py) · [Log](gain_check.log)

## Scope and policy

Use $d=128$, $D=.02592$, $T=1.0001$, $\delta=.02/\sqrt{128}$, $\gamma=\sqrt{2D}/T$. Keep [full-class safety and information rules](../../window.md#game). Allow every objective at $\Delta<D/T^2$. In the window $D/T^2\le\Delta\le D$, write $s=\sqrt{2\Delta}$. Allow arbitrary orientations and admissible additive offsets of either family.

* The inner cone has coordinates $(x_1,z,w)$ of dimensions $(1,111,16)$, $b=1/4$, $a=\sqrt{1-b^2}$ and
$$
 f(x)=\tfrac12\|x\|^2-sx_1+\tfrac32\operatorname{dist}^2((x_1,z),\{(t,z):a\|z\|+b(t-s)\le0\}).
$$
* The scored cone is $s^2 f_{\rm sc}(x/s)$ with the global scored extension from [two smooth cones](../../double_cone.md#global-extensions), axis $e_1$.

Both have minimizer $s e_1$, negative gradient $s e_1$ at zero, and curvature bounds 1 and 4. The clean objective precedes private randomness, and bounded errors may depend on the query and history.

Let $U$ have 62 Haar-oriented centered unit regular simplex columns $u_i$. Read $y_i$ at $Ru_i$ with $R=.16$. Propose $v=-Uy/\|Uy\|$, using $u_1$ for zero score. For $A=.2$, $B=.3125$, read $y_-$ and $y_+$ at $-A\gamma v$ and $B\gamma v$. Return $Lv$ where
$$
 L=\gamma\operatorname{clip}_{[0,.1]}
 \left(\frac{y_--y_+-2\delta-\gamma^2(2A^2-B^2/2)}
 {2\gamma^2(A+B)}\right).
$$
All 64 sites and the output are feasible. The ray proof gives per-run safety even off the score set, so the lower window needs only $D/T^2<(1-.00019)D$.

## A conditional certificate

Let $P$ project onto the 61-dimensional span, $H$ center vectors in $\mathbb R^{62}$, $\rho=62/61$, $t=U^\top e_1$, $p=\|Pe_1\|^2$ and $z_v=v_1$. For any $\lambda>0$ and scalar $c_0$, distance from $Pe_1$ to the positive ray of $v$ gives
$$
 p-(z_v)_+^2 \ \le\ \left\|Pe_1+\frac{Uy}{\rho\lambda}\right\|^2
 =\frac{\|H(y+\lambda t)\|^2}{\rho\lambda^2}
 \le\frac{\sum_i(y_i-c_0+\lambda t_i)^2}{\rho\lambda^2}.
$$
Indeed $UU^\top=\rho P$ and $U^\top U=\rho H$. This covers the zero score. Constants in clean readings are free to remove. Conditional on $p$, each $t_i/\sqrt p$ is a spherical coordinate in dimension 61 by rotational invariance inside the span. In particular, for $x=t_i^2$,
$$
 \mathbb E[x^j\mid p]=p^j L_j,\qquad L_j=\prod_{k=0}^{j-1}\frac{1+2k}{61+2k}.
$$
Errors are bounded pointwise before averaging. Independence across readings is unnecessary.

Suppose the nonnegative penalty above the affine quadratic vanishes throughout the output ball of radius $.1\gamma$, and its value at the positive ray site is at most $F_+$. If
$$
 \frac{1.5 A^2\gamma^2+4\delta+F_+}{s\gamma(A+B)}\le m,
$$
then $L\ge\min(s(z_v-m)_+/2,.1\gamma)$. For $z_v\ge m\ge.395$ the gain $s z_v L-L^2/2$ increases throughout the output range. For the uncapped lower step this gain is at least $s^2(z_v^2-m^2)/4$. For the capped case use $.1\gamma/s\ge .1/T$. The checker compares the resulting affine gain with a quadratic at interval endpoints. Together with safety this yields
$$
 f(0)-f(Lv)\ \ge\ C s^2\big[(z_v)_+^2-m^2\big]_+,
$$
where $C=.11$ for $m=.395$ or $.50$. At $m=.395$, if $p\le.70$ then $z_v\le\sqrt p<.837$ and $C=.14$ works.

## Inner cone

The penalty vanishes through radius $bs$ and $F_+=1.5(B\gamma-bs)^2$ suffices by the cone distance formula. This gives $m=.395$.

Use $\lambda=.044$ and remove the offset, $R^2/2$ and $\mu=.01144$ from each reading. Conditional on $(p,t_i)$, the transverse unit direction is uniform on the sphere orthogonal to $e_1$ by rotations fixing that axis. Thus $w=\|(u_i)_z\|/\sqrt{1-x}$ satisfies $w^2\sim{\rm Beta}(111/2,8)$, independent of $(p,t_i)$, and
$$
 M_j=\mathbb E[w^j]=\prod_{k=0}^7\frac{111+2k}{111+2k+j}.
$$
This statement integrates over the span. It need not hold when conditioning on that entire span or the transcript.

Write $A_0=Ra$, $B_0=Rb$, $H_0=-bs$, $\eta=\lambda-sR$. Since $R<as$ the apex branch is absent. The clean residual is
$$
 W=\eta t_i-\mu+\tfrac32[A_0 w\sqrt{1-x}+B_0t_i+H_0]_+^2.
$$
Temporarily remove the positive part. On the exceptional event the actual residual is bounded by .02 in magnitude. This event requires $|t_i|>.65$ or $w^2<1/2$. Conditional on $p$, $x$ is stochastically bounded by $\mathrm{Beta}(1,30)$, while $w^2$ dominates $\mathrm{Beta}(55,8)$. Consequently replacing the hinge by its untruncated expression in the expected square costs at most
$$
 .02^2\left[(1-.65^2)^{30}+\Pr\{{\rm Beta}(55,8)<1/2\}\right]<3\cdot10^{-11}.
$$

For the untruncated square write the residual as
$$
 j w^2(1-x)+n w\sqrt{1-x}+c+e x +t_i(f w\sqrt{1-x}+g),
$$
where
$$
 j=1.5A_0^2,\ n=3A_0 H_0,\ c=1.5H_0^2-\mu,\ e=1.5B_0^2,\ f=3A_0B_0,\ g=\eta+3B_0H_0.
$$
Averaging over sign and $w$ at fixed $x$ gives
$$
 \begin{aligned}
 &j^2 M_4(1-x)^2+M_2(1-x)(n^2+2j(c+ex)+xf^2)+(c+ex)^2+xg^2\\
 &\quad +2jnM_3(1-x)^{3/2}+2M_1[n(c+ex)+xfg]\sqrt{1-x}.
 \end{aligned}
$$
The last two multipliers have signs negative and positive respectively. Bound $(1-x)^{3/2}$ below by $1-3x/2+3x^2/8$ and $\sqrt{1-x}$ above by $1-x/2-x^2/8$, by Taylor's theorem. For the resulting cubic $\sum_j P_j x^j$ the checker verifies $P_2L_2+[P_3]_+L_3<0$. Thus $V(p)=P_0+P_1L_1p$ plus the clipping correction bounds $\mathbb E[W^2\mid p]$.

By Young's inequality a noisy squared residual is at most $(15/8)W^2+(15/7)\delta^2$. The conditional certificate and the convex positive part give
$$
 \mathbb E\!\left[\big[(z_v)_+^2-.395^2\big]_+\mid p\right]
 \ \ge\ \left[p-.395^2-\frac{61}{\lambda^2}
 \left(\frac{15}8 V(p)+\frac{15}7\delta^2\right)\right]_+
 \ \ge\ .688[p-.606]_+ .
$$
The rational checker encloses $s$ in 64 subintervals. It obtains slope at least .68915 and intercept magnitude at most .41646 for the affine expression before taking its positive part.

For $p>.70$, $.11(.70-.606)>.14(.66-.606)$. Therefore expected gain conditional on $p$ is at least $.14 s^2(.688)[\min(p,.66)-.606]_+$ across the whole range. A nested random 60-plane gives $p'\le p$ of law $\mathrm{Beta}(30,34)$. For $J(t)=\mathbb E[(p'-t)_+]$, one has
$$
 J(t)=\tfrac{30}{64}\Pr\{{\rm Beta}(31,34)>t\}-t\Pr\{p'>t\}.
$$
The fractional gain relative to $D$ is at least $.14(.688)(2/T^2)[J(.606)-J(.66)]>.000051$.

## Scored cone

Use the scalar function $G$ from the [fixed obstruction](../../double_cone.md#global-extensions). In normalized coordinates $(t,z)$ its global extension equals $G(\|z\|+\kappa t)$ whenever $t<1$, with $\kappa=.115$. Indeed in the conjugate proof the derivative beyond dual radius $3\|z\|$ is at most $\kappa(t-1)-\kappa^2\rho/3<0$. The scalar supremum also stays below that radius. All sites here have $t<1$. The function $G$ vanishes up to $\kappa$, has slope in $[0,C_0]$ with $C_0=1/1.15$, and is 3-smooth.

The output penalty is zero since $.1\sqrt{1+\kappa^2}<\kappa$. At the positive ray site take $F_+=1.5\gamma^2(B\sqrt{1+\kappa^2}-\kappa)^2$ using $s\ge\gamma$. This gives $m=.50$.

Remove the offset, $R^2/2$ and $s^2G(R/s)$. Take $\lambda=sR(1-\kappa G'(R/s))\ge\gamma R(1-\kappa C_0)$ only in the analysis. The clean residual is bounded in magnitude by $W_0 t_i^2$, where
$$
 W_0=C_0\sqrt{2D}R+1.5\kappa^2R^2.
$$
Indeed replacing $\sqrt{1-t_i^2}$ by 1 costs at most $C_0sRt_i^2$, and Taylor expansion in the axial argument adds the second term. The conditional certificate now gives
$$
 \mathbb E\!\left[\big[(z_v)_+^2-.50^2\big]_+\mid p\right]
 \ \ge\ p-.25-\frac{61}{\lambda^2}
 \left(\delta^2+2\delta W_0 p/61+3W_0^2p^2/(61\cdot63)\right).
$$
The right side is concave and exceeds .042 on $[.54,1]$. Since $\Pr\{p'\ge.54\}>.1267$, the ray gains more than $.00117D$ in expectation by the precise checker values.

Run the checker with Python 3 in this directory. Only the standard library is needed. The proof handles every allowed error sequence on both families. Extending it requires a conditional mean-square residual bound and a useful contrast penalty bound on the same objectives.

