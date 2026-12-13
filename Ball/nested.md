# Concealing a direction until an angular threshold

For unrestricted adaptive algorithms with $k=\lfloor d/2\rfloor$,
$$
\liminf_{d\to\infty} V_{\rm adaptive}(d,c_d)
\ \ge\ 1.00413576268
$$
for every sequence $c_d\ge0$. We use only exact reports. The construction conceals a component until the learner can align a query direction with the initially visible signal. Increasing the query radius cannot defeat this condition.

## Objective

Take independent uniform unit vectors $e,w$. Fix
$$
s=\tfrac12,\quad t=.138,\quad \tau=.1381,\quad a=.112,\quad B=.126,\quad
\ell=\tfrac34,\quad \delta=.1 .
$$
Put $A_d=\sqrt{1-d^{-1/4}-B^2}$ for sufficiently large $d$, $A=\sqrt{1-B^2}$, and
$$
u=A_de+Bw,\qquad q=ae+Bw,\qquad g=u-q .
$$
Define a cylinder and its extension by one point,
$$
m=a\tau,\quad r=a\sqrt{\tau(1-\tau)},\qquad
K_0=\{ye+v: |y|\le m,\ v\perp e,\ \|v\|\le r\},\quad
K=\operatorname{conv}(K_0\cup\{q\}).
$$
Use
$$
R(x)=\max_{p\in K}\left(p^\top x-\frac{\|p\|^2}{2\ell}\right),\qquad
f(x)=2\|x\|^2-4g^\top x-4R(x).
$$
In particular $f(0)=0$. The unique maximizing vector is $\nabla R(x)=\operatorname{Proj}_K(\ell x)$, so $R$ is convex and $\ell$-smooth. Thus the curvature of $f$ is in $[1,4]$.

Write $\sigma_0(z)=m|e^\top z|+r\|z-(e^\top z)e\|$. If $q^\top z\ge\sigma_0(z)$ then $q$ maximizes the linear functional $z$ over $K$. With $z=u-q/\ell$, the two sides converge respectively to
$$
a(A-a/\ell)+B^2(1-1/\ell)>.089,\qquad
m(A-a/\ell)+rB(1/\ell-1)<.015.
$$
Hence $q=\operatorname{Proj}_K(\ell u)$ and $\nabla f(u)=0$ with probability $1-o(1)$. Also $\|u\|\le1$ with probability $1-o(1)$ since $e^\top w=O_P(d^{-1/2})$. Restrict the prior to these good draws at the end.

## Why an adaptive learner sees only $e$ at first

For the first $n=\lfloor td\rfloor$ calls simulate the objective with $K_0$ in place of $K$. Thereafter supply the true values. In the first phase pad the query frame by one new orthogonal direction at every step and reveal the coordinate of $e$ in that direction. This suffices to simulate the reports. Given the revealed coordinates, the residual of $e$ is uniform on the sphere of the prescribed radius in the orthogonal complement, by induction. The squared norm revealed through step $n$ has the usual $\operatorname{Beta}(n/2,(d-n)/2)$ law, even under this adaptive choice of frame. Thus all nonzero first-phase queries $x=\alpha e+\beta v$, with $\beta\ge0$ and $v$ a unit vector perpendicular to $e$, satisfy
$$
\frac{|\alpha|}{\|x\|}\le\sqrt t+o_P(1).
$$
In particular $\beta>0$ with high probability. Conditional on $e$ and the seed, these $v$ are independent of $w$, so $\max |v^\top w|=o_P(1)$ by a union bound.

For $p=\operatorname{Proj}_{K_0}(\ell x)$ it suffices to check
$(q-p)^\top(\ell x-p)\le0$ to ensure the same projection on $K$. The two components of $p$ are obtained by clipping $\ell\alpha$ to $[-m,m]$ and $\ell\beta$ to $[0,r]$. The transverse contribution is nonpositive since $Bv^\top w<r$. The axial contribution is nonpositive unless $\ell\alpha>m$, since $a+Be^\top w>-m$ with high probability. In that case choose a fixed $L$ strictly between $\sqrt{t/(1-t)}$ and $\sqrt{\tau/(1-\tau)}$. With high probability $\alpha\le L\beta$, and
$$
\ell\alpha-m\le L(\ell\beta-r),\qquad
L(a+Be^\top w-m)<r-Bv^\top w.
$$
Indeed $Lr<m$ and $L(a-m)<r$. Both coordinates clip, and the total inner product is nonpositive. This argument holds simultaneously for the whole first phase, including arbitrarily short probes. The two transcripts therefore agree with probability $1-o(1)$.

## Remaining information and loss

Continue the padded $e$ frame through all $k$ calls. Start a separate padded frame for $w$ after call $n$ and reveal one coordinate of $w$ per subsequent call. The enlarged data $\mathcal D$ include the private seed. Every simulated report is computable from them. Inductively the two residuals remain conditionally independent and uniform on their respective remaining spheres. The conditional means $\bar e,\bar w$ are the revealed projections and satisfy
$$
\|\bar e\|^2\to s,\qquad\|\bar w\|^2\to s-t.
$$
All cross inner products between either of $e,\bar e$ and either of $w,\bar w$ go to zero in probability. For the two means this follows by conditional Jensen from $\bar e^\top\bar w=\mathbb E[e^\top w\mid\mathcal D]$. For the mixed pairs the residual conditional variances are $O(1/d)$.

Write $\bar u,\bar q$ for the corresponding conditional means, and set
$$
z=\bar u-q/\ell+\delta(q-\bar q).
$$
The following support check is the reason for the small tilt $\delta$. Define
$$
C=saA+(s-t)B^2,\qquad W=(1-s)a^2+(1-s+t)B^2,\qquad
h=sA-a/\ell+\delta(1-s)a.
$$
Then $e^\top z\to h$ and
$$
\begin{aligned}
q^\top z&\to C-(a^2+B^2)/\ell+\delta W>.0250475,\\
\|z\|^2&\to J=s-tB^2-2C/\ell+(a^2+B^2)/\ell^2
                  +W\delta(\delta-2/\ell),\\
\sigma_0(z)&\to m|h|+r\sqrt{J-h^2}<.0250207 .
\end{aligned}
$$
Consequently $(p-q)^\top z\le0$ for all $p\in K$ with probability tending to one. On that event expand the definition of $R$ around $q$ and complete a square in $p-q$ to get, for every $X$,
$$
R(X)\le q^\top X-\|q\|^2/(2\ell)
     +\tfrac{\ell}{2}\|X-q/\ell-z\|^2 .
$$
Since $q$ is the projection at $u$, the simulated output obeys
$$
\frac{f(X)-f(u)}2
\ge \|X-u\|^2-\ell\|X-\bar u-\delta(q-\bar q)\|^2 .
$$
All terms are uniformly bounded for outputs in the ball. Removing the good-event indicators costs $o(1)$ in expectation. Condition on $\mathcal D$ to cancel both cross terms, then drop $(1-\ell)\mathbb E\|X-\bar u\|^2\ge0$. The limiting lower bound for the expected gap is
$$
2[1-s+tB^2-\ell\delta^2 W]=1.00413576268 .
$$
The coupling error and the cost of conditioning on admissible draws are $o(1)$ uniformly in the algorithm. Averaging over this prior lower-bounds the worst fixed objective against any private strategy.

The proof still allows two coordinates per late query. Its gain comes from the angular shape of the concealed region and the support test for the conditional loss.

## The order of the penalty when the sampling fraction is small

There is a more general consequence of angular concealment. Write $V(d,k,0)$ for the private adaptive minimax risk with $k$ further exact calls. If $k/d\to s\in(0,1]$, then
$$
\liminf V(d,k,0)\ge 2(1-s)+\frac9{512}s^3.
\tag{1}
$$
For $s_d=k/d\to0$ with $k/\log d\to\infty$ one also has
$$
\liminf\frac{V(d,k,0)-2(1-s_d)}{s_d^3}\ge\frac9{512}.
\tag{2}
$$
For $k\le d$ the exact finite-dimensional [batch upper bound](batch.md) bounds the excess by $2s_d\theta(s_d)^2$, with $\theta(s_d)/s_d\to3/8$. Thus the limsup in (2) is at most $9/32$. Thus the optimum adaptive excess over the shifted-quadratic benchmark has order $(k/d)^3$ throughout this sublinear regime. The lower statements hold unchanged with admissible noise since exact reports are available to the adversary.

### Fixed positive sampling fraction

Use the objective and independent sphere prior above, with $K_0$ now a ball centered at zero. Take
$$
t=s/4,\quad a=B=3s/16,\quad
r=a\sqrt t(1+s/8)
$$
as the pilot fraction, coefficients and ball radius, and set $\delta=0$. If $k>d$ but $k/d\to1$, pad a frame only until it spans the whole space. In the pilot simulation, simultaneously for all nonzero probes,
$q^\top x/\|x\|\le a\sqrt t+o_P(1)<r$ with high probability. Hence the radial projection on the ball also projects onto $K$. At $u$, the limiting value of $q^\top(u-q/\ell)$ is $a(A-5a/3)> .66a$, whereas $\|u-q/\ell\|$ has limit at most 1 and $r\le .5625a$.

For $z=\bar u-q/\ell$ the same projected inner products as above give
$$
\lim \|z\|^2
=s-ta^2-\tfrac83(saA+(s-t)a^2)+\tfrac{32}9a^2\le s,
$$
where limits of random variables are in probability. At $s=1$ one may use $\|e-\bar e\|\to0$ directly to handle mixed inner products. Further,
$$
\lim \frac{q^\top z}{as}=A-\tfrac12+\tfrac9{64}s
\ge\tfrac12+\tfrac9{64}s-\tfrac9{256}s^2
>\tfrac12+\tfrac1{16}s=\frac{r\sqrt s}{as}.
$$
Thus $q$ supports $K$ at $z$. Taking $\delta=0$ in the conditional loss argument gives (1).

### A prior with no radius slack

The small excess in (2) requires better control than an $o(1)$ perturbation of the benchmark. In this part write $s=k/d$, choose an arbitrary fixed $0<\gamma<1/2$, and put
$$
n=\lfloor k/4\rfloor,\qquad a=B=\tfrac3{16}(1-\gamma)s,\qquad
r=a\sqrt{s/4}(1+\gamma/8).
$$
Keep the round $K_0$. For the same independent uniform unit vectors define
$$
D=e^\top w,\quad A=\sqrt{1-a^2},\quad
A'=\sqrt{1-a^2+a^2D^2}-aD,\quad
u=A'e+aw,\quad q=(a+A'-A)e+aw .
$$
Now $\|u\|=1$ exactly and $g=(A-a)e$ is independent of $D$ given $e$. Simulate the first $n$ queries using only $K_0$ as before, then give the genie $D$ in addition to the coordinates needed to simulate all remaining responses.

Let $P$ and $Q$ denote the projectors onto the padded spans of all queries and of the later queries, of ranks $k$ and $k-n$ respectively. Maintain $\operatorname{ran}Q\subset\operatorname{ran}P$ at every step by enlarging the first span first, and padding the second inside it when needed. Reveal one new $e$ coordinate in the growing first frame at every call and one new $w$ coordinate in the second at every late call. Let $\mathcal D$ denote all genie data, including the seed. By rotational invariance on $\ker P$ we have $\bar e=Pe$ and $\bar w=\mathbb E[Pw\mid\mathcal D]$.

Two details control the information granted by revealing $D$.

* Conditional on $D$, the Gram matrix of $Pe,Pw$ has the same law as for a fixed rank-$k$ projector. To see this, expose both vector coordinates along the growing $P$ frame for the analysis, keeping the extra coordinates hidden from the simulation. Each new direction uses only past information, and the pair of residuals is rotation invariant in the common complement with its Gram matrix prescribed. In particular $\mathbb E[\|Pe\|^2\mid D]=s$ and $\mathbb E[(Pe)^\top w\mid D]=sD$.
* To bound $\mathbb E\|\bar w\|^2$, give the entire $e$ as well. Conditional on $e,D$, the residual $w-De$ is uniform in $e^\perp$ of radius $\sqrt{1-D^2}$. During the first phase no $w$ coordinates were used. Thereafter one fresh coordinate of this residual per call suffices for the $Q$ observations, padding when necessary. Hence
$$
\mathbb E\|\bar w\|^2\le
\mathbb E\left[D^2+(1-D^2)\frac{k-n}{d-1}\right]
=\frac{k-n+1}{d}.
$$

Since $\bar u=A'Pe+a\bar w$, the cross term satisfies $\mathbb E[A'(Pe)^\top\bar w]=\mathbb E[A'(Pe)^\top w]=s\mathbb E[A'D]$. The identity $(A')^2+2aA'D=1-a^2$ now gives the exact bound
$$
\mathbb E\|\bar u\|^2\le s(1-a^2)+a^2\frac{k-n+1}{d}
=s-a^2\frac{n-1}{d}.
\tag{3}
$$

### Exceptional probabilities and support

In the estimates that follow, each normalized convergence in probability holds with exceptional probability $o(s^3)$ for **every fixed positive tolerance**. Indeed the $\chi^2$ representation of spherical projection norms gives tails $O(\exp(-c k))$ at fixed relative tolerances for ranks $n,k$. For a fixed common frame and independent $e,w$, conditioning on $Pe$ gives the same tail order for $|(Pe)^\top w|>\varepsilon s$ after restricting to $\|Pe\|\le2\sqrt s$. The Gram law above transfers both bounds to the adaptive frame. Spherical tails also give $D\to0$ and, for all nonzero simulated pilot sites, $\max |w^\top x|/(\|x\|\sqrt s)\to0$ by a union bound over at most $k$ sites independent of $w$. Polynomial factors times $\exp(-c k)$ are negligible compared with $s^3$ under the stated growth assumption. Finally $\|\bar w\|\le2\sqrt s$ except with probability $o(s^3)$, by conditional Jensen applied to $(\|Pw\|-\tfrac32\sqrt s)_+$ and Markov's inequality.

We have $(A'-A)/a\to0$. The pilot projections of $e$ have norm $(1+o_P(1))\sqrt{s/4}$, so all pilot sites satisfy the required angular test $q^\top x\le r\|x\|$ outside an event of probability $o(s^3)$. Also $q^\top(u-q/\ell)/a\to1$ and $r/a\to0$, ensuring the minimizer condition. At $z=\bar u-q/\ell$ the preceding controls give
$$
\frac{\|z\|}{\sqrt s}\to1,\qquad
\frac{q^\top\bar u}{as}\to1,\qquad
\frac{q^\top z}{as}\to1-\frac{2a}{\ell s}=\frac{1+\gamma}2
>\frac{1+\gamma/8}2=\frac{r\sqrt s}{as}.
$$
For the middle limit, the main term is $(a+A'-A)A'\|Pe\|^2$, the mixed inner product $(Pe)^\top w$ is $o_P(s)$, and the remaining contribution is bounded by $a\|q\|\|\bar w\|=O_P(a^2\sqrt s)$. All these tests therefore fail with probability at most $o(s^3)$.

Use the same quadratic lower bound with $\delta=0$ and (3). Bounded gaps and the exceptional probability control allow coupling and conditioning on admissible draws at total cost $o(s^3)$. This yields
$$
V(d,k,0)\ge 2(1-s)+2a^2\frac{n-1}{d}-o(s^3).
$$
Dividing the excess by $s^3$ gives a liminf of at least $2(3/16)^2(1-\gamma)^2/4$, since $(n-1)/k\to1/4$. Letting $\gamma\downarrow0$ proves (2).
