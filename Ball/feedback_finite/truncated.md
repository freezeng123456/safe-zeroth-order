# A fixed batch at 1,536 dimensions

With $d=1536$ and $k=768$ paid values, every private fixed batch in the [unit-ball model](../README.md) has worst expected objective gap **above 1.02991**. This holds with exact reports and therefore at every allowed noise level. The [integer certificate](truncated.py) uses only the Python standard library.

We change the [angular prior](angular.md) by cutting away a cap of the ball that conceals the second axis. The extra exposed rows are predictable from the first axis. Their cost is small. For the remaining exposures the important quantities are the entropy **conditional on the first axis** and the curvature **transverse to its measured projection**. We bound both before averaging over the projection.

## The objective and the observations

Take a Haar orthonormal pair $(e,r)$ independently of the private tape. Set
$$
 a=.187,\quad B=.193,\quad \eta=.0735,\quad \delta=.079,\quad
 \ell=3/4,\quad c=.8195,\quad \alpha=.91 .
$$
Here $c$ is a coefficient of a supporting vector, independent of the oracle noise. Write
$$
 A=\sqrt{1-B^2},\quad G=A-a,\quad u=Ae+Br,\quad
 q=ae+Br=bv_0,\quad b=\sqrt{a^2+B^2},\quad \rho=\eta b.
$$
Use the convex compact sets and objective
$$
 K_0=\{p:\|p\|\le\rho,\ e^\top p\le\delta\rho\},
 \qquad K=\operatorname{conv}(K_0\cup\{q\}),
$$
$$
 H(x)=\max_{p\in K}\{p^\top x-\|p\|^2/(2\ell)\},\qquad
 f(x)=2\|x\|^2-4G e^\top x-4H(x).
$$
Here $\nabla H(x)=\operatorname{Proj}_K(\ell x)$, so $f$ has curvature in $[1,4]$ and $f(0)=0$. Since $aA+B^2-b^2/\ell>\rho(1+b/\ell)$, the point $q$ maximizes the linear form $u-q/\ell$ over $K$. Thus $\nabla H(u)=q$ and $u$ is the minimizer.

For any nonzero site with direction $h$, reveal $r^\top h$ on either of the following events.
* A row in $J$ has $e^\top h>\delta$.
* An additional hit in $M$ has $e^\top h\le\delta$ and $v_0^\top h>\eta$.

Elsewhere, projecting $\ell x$ onto the radius-$\rho$ ball gives a point in $K_0$. The residual is zero or a positive multiple of $h$, whose support over the ball dominates $q^\top h$. This also gives the projection onto $K$. On the revealed rows the two inner products with $e,r$ determine the report by symmetry. Zero sites give no information.

Fix the private tape and pad the sites to a $k$-plane with projector $P$. Give the learner
$$
 y=Pe,\quad R=\|y\|^2,\quad U=\sqrt R,\quad n=y/U,\quad
 T=n^\top r=\sqrt{1-R}\,Z,
$$
together with $M$ and the projections on the revealed rows. Call the resulting data $\mathcal T$. The set $J$ is already determined by $y$. Put $N=d-2$ and $n_*=d-1$. As in the [projection laws](angular.md#reveal-the-component-along-the-measured-signal), $2R-1,Z,n$ are independent, the first two sphere coordinates in dimensions $k+1,n_*$ respectively, and $n$ uniform on the unit sphere of the plane. Conditional on $y,T$, the vector $(P-nn^\top)r$ has the law of $\sqrt{1-Z^2}$ times the first $k-1$ coordinates of a uniform unit sphere point in dimension $N$, embedded into the measured plane perpendicular to $n$. Let $m$ be its posterior mean given $\mathcal T$. Rotations fixing the plane preserve the data, so the conditional expected objective has its unique unconstrained minimizer in the plane. Using this minimizer to bound the risk from below allows arbitrary postprocessing.

## A translated support cone

Put
$$
 D=.4\rho,\qquad q'=q+De=b'v,\qquad v=\lambda e+\mu r,\qquad
 (\lambda,\mu)=(a+D,B)/b'.
$$
Every $p\in K_0$ satisfies $\|p+De\|\le r'=\sqrt{\rho^2+2D\delta\rho+D^2}$. Thus $q$ supports $K$ in every direction in the cone
$$
 v^\top z\ge\tau\|z-(v^\top z)v\|,\qquad
 \tau=\frac{r'}{\sqrt{b'^2-r'^2}}.
$$
Expanding the maximum defining $H$ around $q$ and completing a square in $p-q$ gives, for every such $z$,
$$
 \frac{f(X)-f(u)}{2}\ge
 \|X-u\|^2-\ell\|X-q/\ell-z\|^2. \tag{1}
$$

Write $V_0=v_0^\top n=(aU+BT)/b$, $V=v^\top n=\lambda U+\mu T$, $F=\sqrt{1-V^2}$, $j=F+\tau V$, $L=cU$. The first supporting vector is
$$
 z_0=L\left(\frac{n-Vv}{F}+\tau v\right).
$$
It has axial component $Lj$ along $n$, squared length $L^2(1+\tau^2)$, and
$$
 q^\top z_0=L\left((b'-D\lambda)\tau-D\frac{U-\lambda V}{F}\right).
$$
Write the conditional minimizer as $X=t n+x$ with $x\perp n$ in the plane. For $z=z_0$, conditioning the right side of (1) and minimizing the quadratic in $t$ gives
$$
 \mathcal B/2+(1-\ell)\|x\|^2-2\ell L\mu(V/F-\tau)m^\top x,
$$
where
$$
 \mathcal B=2\left[1-b^2/\ell-4G^2R+6GLUj-2q^\top z_0
       -\ell L^2(1+\tau^2+3j^2)\right]. \tag{2}
$$

## Recovering transverse curvature

Restrict initially to $\mathcal G=\{|2R-1|\le.22,\ |Z|\le.16\}$. Here $V_0>0$, $\tau<V\le.64$, $F\ge.76$, $U\ge\lambda V$, and $\lambda\ge VU$. The first-order condition
$$
 X=Gy+\mathbb E[\operatorname{Proj}_K(\ell X)\mid\mathcal T]
$$
gives $t\ge GU-\rho>0$ and $\|x\|\le b$, hence $v^\top X\ge z_{\min}=V(GU-\rho)-bF$. Improve (1) with a vector adapted to the output,
$$
 h=\operatorname{Proj}_{\{n,v\}^\perp} x,\qquad
 z=z_0+h+\tau v(\sqrt{L^2+\|h\|^2}-L).
$$
Since $h$ is perpendicular to both $n,v$, this $z$ is on the boundary of the same cone. The increment on the right of (1) is at least
$$
 \ell f_1\|h\|^2+2D e^\top h,\qquad
 f_1=1-\tau^2-\frac{\tau}{L}
 \left(\frac{b'-D\lambda}{\ell}+\tau L-z_{\min}\right)_+ .
$$
Indeed the square-root difference is at most both $\|h\|$ and $\|h\|^2/(2L)$. The linear term from $q=b'v-De$ contributes $2D e^\top h$. Since $e^\top x=0$ and $x^\top v=\mu r^\top x$,
$$
 \mathbb E[e^\top h\mid\mathcal T]
 =-\mu\frac{\lambda-VU}{F^2}m^\top x,\qquad
 \|h\|^2=\|x\|^2-\frac{\mu^2(r^\top x)^2}{F^2}.
$$
The latter is at least $(1-.59\mu^2/F^2)\|x\|^2$ on $\|Pr\|^2\le.59$. Both $f_1$ and this coefficient are in $[0,1]$ on $\mathcal G$. On the exceptional projection event use $\|h\|^2\ge0$, charging at most $\ell b^2$ to the half-gap even if the event depends on the transcript.

Now minimize over $x$ and restore objective units. Put
$$
 C=1-\ell+\ell f_1(1-.59\mu^2/F^2),\qquad
 W=\frac{2\mu^2}{C}\left[\ell L(V/F-\tau)+D\frac{\lambda-VU}{F^2}\right]^2.
$$
The sphere-coordinate tail bound $\Pr(S_j>t)\le e^{-jt^2/2}$ for dimension $j$ gives $\Pr(\mathcal G^c)<\epsilon=2.3\cdot 10^{-8}$ and $\Pr(\|Pr\|^2>.59)<\epsilon_P=8\cdot10^{-6}$. Since $\mathcal B\le20$ everywhere by $|j|\le\sqrt{1+\tau^2}$ and $|q^\top z_0|\le bL\sqrt{1+\tau^2}$, the expected gap is at least
$$
 \mathbb E\mathcal B-\mathbb E[1_{\mathcal G}W\|m\|^2]
       -20\epsilon-2\ell b^2\epsilon_P . \tag{3}
$$

## Entropy of the exposed rows

Condition on $y,T$. In the sphere representation above let $Y$ be uniform on the unit sphere in dimension $N$. Each exposed coordinate requires one linear measurement of $Y$. For a possible mask $I$ of additional hits, write $P_J,P_I$ for the nested projectors onto the rows in $J$ and $J\cup I$ in these coordinates, with ranks $r_J$ and $r_J+r_I=r_*$. Put $w=P_I Y$ and $g(w)=\mathbb E[Y\mid M=I,w,y,T]$, extended by $w$ off its conditional support. Then $P_Ig=w$. The observations on this mask are determined by $I,w$.

Under the prior conditional only on $y,T$, the exponent $t=\alpha N$ gives
$$
 \mathbb E\exp\left(t g^\top Y-\tfrac t2\|g\|^2-\tfrac t2\|P_JY\|^2\right)
 \le\exp\left(\tfrac12(2.409 r_I+r_J)\right). \tag{4}
$$
To see this, condition on $w$. The perpendicular residual $\xi=Y-w$ is uniform on a sphere of radius $R_*=\sqrt{1-\|w\|^2}$ in $N-r_*$ dimensions. For $a_*=g-w$ the conditional moment generating function of $a_*^\top\xi-\|a_*\|^2/2$ is at most one at exponent $\min(t,(N-r_*)/R_*^2)$ by the sphere-coordinate bound. The variable is at most $R_*^2/2$ by completing a square. Increasing the exponent to $t$ thus costs at most a factor $\exp((tR_*^2-N+r_*)_+/2)$.

The resulting integrand is the maximum of
$$
 \exp(t\|(P_I-P_J)Y\|^2/2)
 \quad\text{and}\quad
 \exp((r_*-(1-\alpha)N-t\|P_JY\|^2)/2).
$$
If $r_*\le(1-\alpha)N$ only the first is needed. Its expectation is at most $(1-\alpha)^{-r_I/2}$ by the [projection moments](angular.md#how-much-can-the-hits-reveal). In the other case bound the maximum by the sum. Divide by the right side of (4). The first ratio is at most $\exp(-(.001r_I+r_J)/2)$ since $\log(1/(1-\alpha))<2.408$. The second is at most $\exp(-(1-\alpha)N/2)<1/2001$. Since $r_*\ge1$ in this case the sum is at most one.

Restrict the positive integrand in (4) to $M=I$ and apply Jensen there. On that mask the expected inner product $g^\top Y$ equals the expected $\|g\|^2$. Average over $I$, use $\mathbb E\|P_JY\|^2=r_J/N$ and use contraction from $Y$ to the hidden vector. This yields
$$
 \alpha N\,\mathbb E[\|m\|^2\mid y,T]
 \le 2\mathcal H(M\mid y,T)+2.409\,\mathbb E[|M|\mid y,T]+1.91|J|, \tag{5}
$$
where the entropy is evaluated at the given $y,T$ in natural units. The last term has no mask entropy because these rows are already identified by $y$.

For a nonzero row direction $h$, write $X_h=n^\top h$. Conditional on $R,Z$, this scalar has the sphere-coordinate law in dimension $k$. If $UX_h\le\delta$, the conditional hit probability given $y,T$ is
$$
 p=\Pr\left(S_N>
 \frac{\eta-V_0 X_h}{(B/b)\sqrt{1-X_h^2}\sqrt{1-Z^2}}\right).
$$
Use entropy subadditivity, and put $h_2(p)=-p\log p-(1-p)\log(1-p)$. With $X_*$ an independent dimension-$k$ sphere coordinate, (5) gives
$$
 \mathbb E[1_{\mathcal G}W\|m\|^2]\le
 \frac{k}{\alpha N}\mathbb E\left[1_{\mathcal G}W
 \begin{cases}
  1.91 & UX_*>\delta,\\
  2h_2(p)+2.409p & UX_*\le\delta.
 \end{cases}\right]. \tag{6}
$$
Here $p$ uses $X_*$ for $X_h$. This expectation is over three independent scalars. It allows arbitrary dependencies between the rows.

## Analytic moments of the base term

Put $s=1/2$, $w=1/(2(d+2))$, $v_*^2=\lambda^2s$, $F_*=\sqrt{1-v_*^2}$, $I=V^2-v_*^2$. Using the second and fourth sphere-coordinate moments of $Z$ and symmetry of $R$ gives
$$
 \Delta=\mathbb E[RI]=\lambda^2w+\mu^2(s^2-w)/n_*,
 \quad W_2=\mathbb E[RV^2]=sv_*^2+\Delta,
$$
$$
 D_2=\mathbb E[RI^2]=\lambda^4sw+
 \frac{2\lambda^2\mu^2(s^2-w)}{n_*}+
 \frac{3\mu^4 s(s^2-w)}{n_*(n_*+2)}.
$$
In particular $\mathbb E[R(R-s)(1-R)]=0$. The one-sided estimates needed for (2) are
$$
 \mathbb EU\le\sqrt s-\frac{w}{8s^{3/2}},
 \qquad \mathbb E[RV]\ge\lambda\left(s^{3/2}+\frac{3w}{8\sqrt s}\right),
$$
$$
 \mathbb E[RF]\ge s F_*-\frac{\Delta}{2F_*}
 -\frac{D_2}{2F_*(F_*+.76)^2}-\frac{\epsilon}{2F_*^3},
 \qquad
 \mathbb E[RFV]\le\sqrt{(s-W_2)W_2}-D_2+\frac{\Delta^2}{s}.
$$
The first two follow from the Taylor polynomials through order three at $s$ for $R^{1/2},R^{3/2}$, whose fourth derivatives have opposite signs. The third uses $F=F_*-I/(2F_*)-I^2/[2F_*(F+F_*)^2]$. For the last use $FV\le\sqrt{V^2(1-V^2)}$. The function $z\mapsto\sqrt{z(1-z)}$ has second derivative at most $-2$. Apply the corresponding quadratic tangent inequality at $W_2/s$ under the measure weighted by $R/s$.

Finally,
$$
 \mathbb E\frac{U(U-\lambda V)}{F}\ge
 \mu^2\left(\frac{s}{F_*}+\frac{\Delta}{2F_*^3}\right)
 -\frac{\lambda^2\mu^2(s^2-w)}{n_* F_*^3}-5\epsilon .
$$
On $\mathcal G$ use the tangent $1/F\ge1/F_*+I/(2F_*^3)$ multiplied by $U(U-\lambda V)\ge0$. On its complement the original quotient has absolute value at most one by $|e^\top(n-Vv)|\le F$, and the substituted product has magnitude at most four since $|U-\lambda V|\le F\le1$ and $F_*>.8$. Expand $U(U-\lambda V)=\mu^2R-\lambda\mu UT$ and use $\mathbb E[UTI]=2\lambda\mu(s^2-w)/n_*$.

## Outward arithmetic

Run `python3 truncated.py` with assertions enabled. It certifies
$$
 \mathbb E\mathcal B>1.03087872,\qquad
 \mathbb E[1_{\mathcal G}W\|m\|^2]<.000966663,\qquad
 20\epsilon+2\ell b^2\epsilon_P<.000001327 .
$$
The bounds are conditional on each private tape after averaging over the same prior. Averaging over tapes now gives the claimed worst fixed-objective lower bound.

The checker uses fractions and fixed-point integers of scale $10^{12}$. For completeness the enclosure for (6) works as follows.

* Partition $2R-1,Z$ on $\mathcal G$ into intervals of width $.001$. Bound every factor in $W$ using interval endpoints. The asserted sign checks justify squaring the positive linear coefficient and lower-bounding its denominator.
* For a nonnegative numerator in $p$, dropping the two square-root factors increases $p$ to at most $1/2$. Both $h_2(p)$ and the rank cost increase up to $1/2$. Round the remaining threshold down to a multiple of $.00005$, capped at $.2$. Use a cumulative upper table of dimension-$N$ masses with tail $e^{-N(.2)^2/2}<10^{-12}$. For a negative numerator charge $2\log 2+2.409<4$.
* Partition $X_*$ on $[-.23,.23]$ into intervals of width $.0002$. Use the adverse endpoint of $V_0$ rounded outward to multiples of $.001$ for each sign of $X_*$. Positive prefix sums allow the cutoff $\delta/U$ to change across boxes. Charge both branches if the cutoff interval touches a bin. The omitted tails cost at most $4\cdot4\cdot10^{-9}$ before multiplying by $W$.
* A dimension-$j$ coordinate has density $c_j g(t)$ where $g(t)=(1-t^2)^{(j-3)/2}$ and $c_j\le\sqrt{(j-1)/(2\pi)}$ by Cauchy–Schwarz. With interval width $h$ and midpoint $m_0$, its mass is at most $c_j h[g(m_0)+h^2\sup g''/24]$. Upper-bound the second derivative by $(j-3)(j-5)t^2(1-t^2)^{(j-7)/2}$ using the extreme absolute coordinates separately. The checker uses $\pi>3.14159$.
* Compute $\log(1/x)$ by scaling $x$ into $[1/2,1]$ with powers of two. For $t=(1-x)/(1+x)$ the expansion of $2\operatorname{atanh} t$ through degree 29 has remainder at most $3t^{31}/31$. Bound positive exponentials from below by their sums through degree 100. Displayed decimals are for reading only.
