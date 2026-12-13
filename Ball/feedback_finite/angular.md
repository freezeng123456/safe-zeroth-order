# A fixed batch at 2,048 dimensions

At $d=2048$, $k=1024$, every private fixed batch in the [unit-ball model](../README.md) has worst expected objective gap **above 1.02912**. The prior uses exact reports throughout, so this also lower bounds the risk with bounded errors. The learner may choose an arbitrary distribution of sites and use arbitrary postprocessing.

The construction combines [angular concealment](../nested.md) with a [posterior entropy bound](../ridge/hit_bound.md). An extra scalar disclosed to the learner makes the loss calculation explicit. Even if several sites expose the hidden axis, their aggregate cost is small. [Rational certificate](angular.py)

## The hard prior

Take a Haar orthonormal pair $(e,r)$ independently of the private tape. Set
$$
 a=.188,\qquad B=.190,\qquad \eta=.078,\qquad \ell=3/4,\qquad
 A=\sqrt{1-B^2},\quad G=A-a,
$$
$$
 u=Ae+Br,\quad q=ae+Br=bv,\quad b=\sqrt{a^2+B^2},\quad
 v=\lambda e+\mu r,\quad (\lambda,\mu)=(a,B)/b .
$$
For the Euclidean unit ball $\mathbb B$, put
$$
 K=\operatorname{conv}(\{q\}\cup \eta b\mathbb B),\qquad
 H(x)=\max_{p\in K}\{p^\top x-\|p\|^2/(2\ell)\},\qquad
 f(x)=2\|x\|^2-4G e^\top x-4H(x).
$$
The unique maximizer is $\nabla H(x)=\operatorname{Proj}_K(\ell x)$. Convexity and $\ell$-smoothness of $H$ give curvature in $[1,4]$ for $f$, and $f(0)=0$.

Let $C=\{z:v^\top z\ge\eta\|z\|\}$. Then $(p-q)^\top z\le0$ for $p\in K$, $z\in C$. In particular $u-q/\ell\in C$ since $aA+B^2-b^2/\ell>\eta b(1+b/\ell)$. Hence $q=\nabla H(u)$ and $u$ minimizes $f$. For any $z\in C$, expanding the maximand around $q$ and completing a square gives
$$
 H(x)\le q^\top x-b^2/(2\ell)+\tfrac\ell2\|x-q/\ell-z\|^2 ,
\qquad
 \frac{f(x)-f(u)}2\ge\|x-u\|^2-\ell\|x-q/\ell-z\|^2. \tag{1}
$$

For each nonzero site $x_i$ let $h_i=x_i/\|x_i\|$. Call $i$ a hit if $v^\top h_i>\eta$, and let $M$ be the hit mask. Zero sites never hit. Off a hit, projecting $\ell x_i$ onto $\eta b\mathbb B$ also projects it onto $K$. Indeed the residual is zero or a positive multiple of $h_i$, and then the support of the ball along that residual dominates $q$. Thus the report requires only $e^\top x_i$ and the known radius there. On a hit, $v^\top x_i$ additionally suffices by axial symmetry.

## Reveal the component along the measured signal

Fix the private tape and pad the sites to a fixed $k$-plane with projector $P$. Disclose
$$
 y=Pe,\qquad R=\|y\|^2,\qquad U=\sqrt R,\qquad n=y/U,\qquad T=n^\top r .
$$
Null events with $U=0$ or $U=1$ can be ignored. Denote by $\mathcal T$ these data together with $M$ and the values of $r^\top h_i$ on hits. This determines every report. Put
$$
 D=d-1,\qquad N=d-2,\qquad
 V=v^\top n=\lambda U+\mu T,\quad F=\sqrt{1-V^2},\qquad
 m=\mathbb E[(P-nn^\top)r\mid\mathcal T].
$$
Rotations fixing the plane give $\mathbb E[e\mid\mathcal T]=y$ and $\mathbb E[v\mid\mathcal T]=Vn+\mu m$. In particular $\mu\|m\|\le F$.

The projection laws are $R\sim\mathrm{Beta}(k/2,k/2)$ and $T=\sqrt{1-R}\,Z_1$ where $Z_1$ is a sphere coordinate in dimension $D$ independent of $y$. Indeed, given $e$, $r$ is uniform in $e^\perp$ and $\|\operatorname{Proj}_{e^\perp} n\|=\sqrt{1-R}$. Given $e,T$, the remaining part of $r$ is uniform on a sphere of radius $\sqrt{1-T^2/(1-R)}$ in $\{e,n\}^\perp$. This space contains the entire $(k-1)$-plane $P\mathbb R^d\cap n^\perp$. Its projected law depends only on $y,T$. Thus conditional on $y,T$, $(P-nn^\top)r$ is a known contraction of a uniform sphere point in dimension $N$.

## Conditional loss

Write $\tau=\eta/\sqrt{1-\eta^2}$, $c_0=.818$ and $j=F+\tau V$. Use the following vector in (1), defined almost surely,
$$
 z=c_0 U\left(\frac{n-Vv}{F}+\tau v\right).
$$
The unit vector in the first term is perpendicular to $v$, so $z$ is on the boundary of $C$. We have $q^\top z=c_0 U b\tau$, $\|z\|^2=c_0^2 R(1+\tau^2)$, and
$$
 \mathbb E[z\mid\mathcal T]=c_0 U\,[j n+(\tau-V/F)\mu m].
$$
Condition on $\mathcal T$ and minimize the quadratic on the right of (1) over all $x$. This gives
$$
 1-b^2/\ell-2c_0 U b\tau-\ell c_0^2R(1+\tau^2)
 -\frac{\|G y-\ell\mathbb E[z\mid\mathcal T]\|^2}{1-\ell}.
$$
Expanding, averaging, using $s=\mathbb E R=1/2$ and $\mathbb E U\le\sqrt{s}$, the expected gap is bounded below by $L-Q$, where
$$
 L=2\left[1-b^2/\ell-4G^2s+6c_0G\mathbb E[Rj]-2c_0 b\tau\sqrt s
       -\ell c_0^2\{(1+\tau^2)s+3\mathbb E[Rj^2]\}\right],\tag{2}
$$
$$
 Q=8\ell^2 c_0^2\mu^2\,\mathbb E[R(V/F-\tau)^2\|m\|^2]. \tag{3}
$$

## How much can the hits reveal?

Let $p$ be the spherical cap probability in dimension $d$ above $\eta$. For $\alpha=.95$,
$$
 \mathbb E\|m\|^2\le
 \frac{kp}{\alpha N}\left[2\{1+\log(1/p)-d\lambda^2\eta^2/2\}
                  +\log(1/(1-\alpha))+1\right]. \tag{4}
$$
This uses a rank-dependent exponent in the [entropy proof](../ridge/hit_bound.md#entropy-proof). Here are the details.

Condition on $y,T$. Write the hidden transverse vector as a contraction of a uniform unit sphere point $Z$ in $N$ dimensions. For each possible mask $J$, let $\Pi_J$ project onto the span of the corresponding hit rows in the $Z$ coordinates. Its rank $r_J$ is at most $|J|\le k<N$. Revealing $M,\Pi_M Z$ suffices. With $w=\Pi_J Z$, define $q_J(w)=\mathbb E[Z\mid M=J,\Pi_J Z=w,y,T]$, extended by zero where undefined. Set $2\gamma_J=\min(\alpha N,N-r_J)>0$.

Integrate over the sphere conditional on $y,T$ alone. Given $w$, the residual is uniform on its sphere in $N-r_J$ dimensions. A unit sphere coordinate in dimension $n$ has moment generating function at most $\exp(t^2/(2n))$, by the even moments $(2i-1)!!/[n(n+2)\cdots(n+2i-2)]$. Thus the perpendicular term is absorbed by the negative square, and the parallel square completes to give
$$
 \mathbb E\exp(2\gamma_J q_J(w)^\top Z-\gamma_J\|q_J(w)\|^2)
 \le\mathbb E\exp(\gamma_J\|w\|^2)
 \le (1-\alpha)^{-r_J/2}.
$$
The second bound follows by expanding the exponential and bounding the $i$th moment of $\|w\|^2$ by $r_J(r_J+2)\cdots(r_J+2i-2)/N^i$. Restrict the positive integrand to $M=J$, then apply Jensen there. With $p_J=\Pr(M=J\mid y,T)>0$, this yields
$$
 2\gamma_J\mathbb E[\|q_J(w)\|^2\mid M=J,y,T]
 \le 2\log(1/p_J)+r_J\log(1/(1-\alpha)).
$$
Replacing $2\gamma_J$ by $\alpha N$ costs at most $r_J$ on the right since $\|q_J(w)\|\le1$. Average over the mask and $y,T$ and use contraction. The entropy term is at most $2H(M\mid y)$.

For each nonzero site, $h_i^\top y$ has subgaussian variance proxy $1/d$ and conditional mean at least $\lambda\eta$ on a hit, since $\mathbb E[e\mid v]=\lambda v$. Tilting its prior by $\exp(t h_i^\top y)$ shows the relative entropy of the hit-conditional law of $y$ against its prior is at least $\sup_{t\ge0}(t\lambda\eta-t^2/(2d))=d\lambda^2\eta^2/2$. Hence its mutual information with that hit indicator is at least $p d\lambda^2\eta^2/2$. Use entropy subadditivity, binary entropy at most $p(1+\log(1/p))$, and $\mathbb E|M|\le kp$ to get (4).

For the numerical cap bound, let $x=1-\eta^2$. The coordinate density constant is at most $\sqrt{(d-1)/(2\pi)}$ by Cauchy–Schwarz for the gamma integral. Integrating the unnormalized density three times by parts gives
$$
 p\le\frac{x^{(d-1)/2}}{\eta\sqrt{2\pi(d-1)}}\left[1-
 \frac{x}{(d+1)\eta^2}\left(1-\frac{3x}{(d+3)\eta^2}\right)\right]<.000206.
$$
Indeed, for $I_j=\int_\eta^1 t^{-2j}(1-t^2)^{(d-3)/2+j}\,dt$ one has $(d-1+2j)I_j=x^{(d-1)/2+j}/\eta^{2j+1}-(2j+1)I_{j+1}$. Drop the negative $I_3$ term. The right side of (4) increases through the substituted cap bound because $d\lambda^2\eta^2/2<4$ and $.000206<e^{-4}$. This gives $\mathbb E\|m\|^2<.001825$.

## Finite-dimensional terms

Let $R_+=.588$, $R_-=1-R_+$, $V_+=.574$, $v_0=\lambda\sqrt{s}$, $F_0=\sqrt{1-v_0^2}$ and $F_-=\sqrt{1-V_+^2}$. Outside probability at most $\epsilon$, $R\in[R_-,R_+]$ and $0\le V\le V_+$, where
$$
 \epsilon=2e^{-(k+1)(2R_+-1)^2/2}
 +e^{-(V_+-v_0)^2/(2\sigma^2)}
 +e^{-D\lambda^2 R_-/(2\mu^2 R_+)},\qquad
 \sigma^2=\frac{\lambda^2}{8(k+1)}+\frac{\mu^2R_+}{D}.
$$
Indeed $2R-1$ is a sphere coordinate in dimension $k+1$. On the stated interval use $\sqrt R\le\sqrt s+(R-s)/(2\sqrt s)$, condition on $R$ to bound the moment generating function of the $Z_1$ term, and then apply the sphere bound to $2R-1$ for the upper tail. The negative tail requires $Z_1<-\lambda\sqrt{R_-}/(\mu\sqrt{R_+})$. On the exceptional event use $\mu\|m\|\le F$ and $(V-\tau F)^2\le1+\tau^2$ in (3), so
$$
 Q\le8\ell^2c_0^2\left[\mu^2 R_+ (V_+/F_- -\tau)^2\mathbb E\|m\|^2+(1+\tau^2)\epsilon\right].
$$
Here $V_+/F_- -\tau>\tau$.

For $w=1/[2(d+2)]=\operatorname{Var}(R)$ and $I=V^2-v_0^2$, expansion using the second and fourth moments of $Z_1$ and symmetry of $R$ gives
$$
 \Delta=\mathbb E[RI]=\lambda^2 w+\mu^2(s^2-w)/D,\qquad
 \mathbb E[RI^2]\le\Delta_2=\lambda^4s w+
 \frac{2\lambda^2\mu^2(s^2-w)}D+
 \frac{3\mu^4 s^3}{D(D+2)}.
$$
In the last term we used $\mathbb E[R(1-R)^2]=s(s^2-w)\le s^3$. The identity $F=F_0-I/(2F_0)-I^2/[2F_0(F+F_0)^2]$ controls the square root. On the good event use $F\ge F_-$, elsewhere $|I|\le1$. Jensen gives $\mathbb E[RV]=\lambda\mathbb E[R^{3/2}]\ge\lambda s^{3/2}$. Thus with $W=\mathbb E[RV^2]=s v_0^2+\Delta$,
$$
 \mathbb E[Rj]\ge s F_0-\frac{\Delta}{2F_0}
 -\frac{\Delta_2}{2F_0(F_0+F_-)^2}-\frac{\epsilon}{2F_0^3}
 +\tau\lambda s^{3/2},\qquad
 \mathbb E[Rj^2]\le s-(1-\tau^2)W+2\tau\sqrt{(s-W)W}.
$$
The second inequality uses Cauchy–Schwarz on $\mathbb E[RFV]$.

Run `python3 angular.py` for rational bounds with roots rounded outwards and positive exponential series truncated from below. The certificate gives $L>1.0297655$ and $Q<.0006358$. Therefore $L-Q>1.02912$. This holds conditionally on every private tape after averaging over a single common prior, proving the worst fixed-objective claim.
