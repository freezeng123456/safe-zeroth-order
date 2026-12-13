# A boundary quadratic where recentering always loses

Fix a unit vector $e$ before the private draw. Use the objective
$$
 f(x)=\tfrac12\|x\|^2+\tfrac34(e^\top x)^2-Ae^\top x,\qquad A=5/2 .
$$
Its minimizer is $e$, its Hessian has eigenvalues $1,5/2$, and $f(0)=0$.
Use zero realized errors throughout. This includes the legal zero-error
transcript when a solver is configured for $c=.02$.

For even $d\ge 8$, $k=d/2$, and $c\in\{0,.02\}$, the expected clean
gap **in excess of [split.fixed](split.py)** is at least

| Method | Excess at the same $k$ calls |
|---|---:|
| [split.feedback](split.py) | $.00166+.666/d$ |
| [recursive.recursive](recursive.py), $2\le B\le \lfloor k/2\rfloor$ blocks | $.00296+.735(B-1)/d$ |

These bounds use the ordinary schedules, including $B=2,4$ when feasible,
in real arithmetic. There is no dimension at which these methods overtake
the fixed method on this family. A separate comparison below holds for
each frame draw and isolates the cost of recentering. The result concerns
these algorithms on one family. It does not compare minimax values or
cover arbitrary nonzero errors.

## Hold the directions, steps and radii fixed

Use $B$ blocks of orthonormal columns $Q_i$, with $C_i$ subtracting
the within-block mean. Write $P_i=Q_i C_i Q_i^\top$. Only the **centered**
spans must be mutually orthogonal. Let
$$
 p_i=\|P_i e\|^2,\quad p=\sum_i p_i\le1,\quad
 s_i=Q_i^\top e,\quad w_i=Q_i C_i(s_i^{\odot2}).
$$
Here the square is coordinatewise. For different coordinates $a,b$,
$|(s_i)_a+(s_i)_b|\le\sqrt2$. Expressing the centered sum of squares
as the sum of squared pairwise differences divided by the block size
gives $\|w_i\|\le\sqrt{2p_i}$. In particular
$|e^\top w_i|\le\sqrt2\,p_i$.

Let $0<t_i=\beta_i/4\le .308$ and $0<h_i\le1/8$. Evaluate the same
centered forward differences at zero for every block, giving the
one-batch control $x=\sum_i x_i$. Alternatively, evaluate at the sum
of previous updates, giving $y=\sum_i y_i$. Expanding the quadratic,
$$
 x_i=t_i(A P_i e-\tfrac34 h_i w_i),\qquad
 y_i=x_i-\tfrac32 t_i m_{i-1}P_i e,\qquad
 m_i=e^\top\sum_{j\le i}y_j,\quad m_0=0.
$$
The isotropic part of the previous iterate vanishes under $P_i$.
The other part reduces the motion along each new projected direction.

Set $L=.82$. Since $.308(A+3\sqrt2/32)<L$, induction gives
$$
 \|x_i\|,\|y_i\|\le L\sqrt{p_i},\qquad
 e^\top y_i\ge t_i p_i(A-\tfrac32 L-3\sqrt2/32)
 \ge 1.13\,t_i p_i .
$$
Indeed, $0\le m_{i-1}\le L$ suffices for both estimates, and
orthogonality gives the same bound on the next partial norm.
All sites have norm at most $L+1/8$, and all output caps in the
specified algorithms are inactive.

At $x$ we have $e^\top x\le Lp$ and $x^\top P_i e\le Lp_i$.
Convexity therefore gives the pathwise inequality
$$
\begin{aligned}
 f(y)-f(x)&\ge \nabla f(x)^\top(y-x)\\
 &\ge \tfrac32\cdot1.13\,[A-L(1+\tfrac32 p)]
       \sum_{j<i} t_i t_j p_i p_j\\
 &\ge .75\sum_{j<i} t_i t_j p_i p_j .
\end{aligned}
$$
Thus the fixed-center control strictly wins whenever two blocks have
nonzero projections. Even its larger updates are still too small.

For the methods here the centered projectors form a Haar orthogonal
decomposition with ranks $r_i$ equal to the respective block sizes
minus one. This follows from rotation invariance of each new frame in
the remaining complement. Write $R=\sum_i r_i=k-B$. Squared coordinates
of a uniform unit vector are normalized independent chi-squares, giving
for $i\ne j$
$$
 \mathbb E[p_i p_j]=\frac{r_i r_j}{d(d+2)},\qquad
 \frac{\mathbb E[p_i p_j p]}{\mathbb E[p_i p_j]}
 =\frac{R+4}{d+4}\le \tfrac12 .
$$
Using the middle line of the pathwise bound yields
$$
 \mathbb E[f(y)-f(x)]\ge
 1.80\sum_{j<i}\frac{t_i t_j r_i r_j}{d(d+2)} .
$$
This loss persists for blocks occupying positive fractions of the
dimension, with steps bounded away from zero.

## Compare with the actual one-batch method

Write $M=\sum_i t_i r_i/d$, $N=\sum_i t_i^2r_i/d$, and
$\rho=(k-1)/d$. For the control, the expected objective divided by
$A^2$ is
$$
 -M+\left(\tfrac12+\frac{3}{2(d+2)}\right)N+
 \frac{3d}{4(d+2)}M^2
$$
plus a nonnegative term from the finite radii. Indeed, simultaneously
negating all frames preserves their law and the projectors and reverses
each $w_i$. The remaining quadratic term in the perturbations is
nonnegative. The display uses
$\mathbb E[(\sum_i t_i p_i)^2]=(dM^2+2N)/(d+2)$.

The fixed method has $M_*=.30\rho$ and $N_*=M_*^2/\rho$. Its finite
radius term in **unscaled objective units** is at most
$$
 \tfrac54(.30\cdot\tfrac34 h)^2\,
 \frac{2(k-1)}{d(d+2)}\le .001/d .
$$
Here $\mathbb E\|w\|^2=2(k-1)/(d(d+2))$ follows by subtracting
$\mathbb E\|s\|^4/k$ from $\mathbb E\sum_a s_a^4$.

By Cauchy-Schwarz, $N\ge M^2/\rho$. Substituting this lower bound
in the display for the control gives a quadratic in $M$ with derivative
at most $-.475$ on $[0,M_*]$, since $d\rho=d/2-1$.
Together with the pathwise comparison, for $M\le M_*$ this proves
$$
 \mathbb E[f(y)-f(X_{\rm fixed})]
 \ge .475 A^2(M_*-M)-.001/d .
$$

## Check the two schedules

All radii under consideration are at most $1/8$. For the two unequal
blocks in `split.feedback`, $m=\max(2,\lfloor(d+40)/80\rfloor)$ is
the second call count and the steps are $.300125,.25$. Thus
$$
 M_*-M=\frac{.30+.05(m-1)-.000125(k-m-1)}{d}
 \ge .225/d+.0005625 .
$$

For [recursive.plan](recursive.py), let $n_i=d-\sum_{j<i} r_j$,
$R_i=\sum_{j\ge i}r_j$. In [certified_block](extrapolate_check.py),
the local rank fraction plus discounted future guarantee is some
$z_i\le R_i/n_i$. This follows by backward induction because
$\beta(2-\beta)\le1$ and the guarantee rounds down. The bisection
tests $(\beta-1)(C-z_i)-z_i$, with $C\ge8/3$. The preceding grid
point has negative sign, so
$$
 t_i\le \frac{2}{8-3z_i}+10^{-15}.
$$
In particular $t_i<.308$. The ranks are nonincreasing, so for
$a_i=(B-i+1)/B$ we have $R_i\le a_i R$ and
$z_i\le R_i/(d-R+R_i)\le a_i/(1+a_i)$.
Hence $t_i$ is bounded above by
$v(a_i)=2(1+a_i)/(8+5a_i)+10^{-15}$.
This function is concave and increasing. Its average over the blocks
is at most $v(3/4)<.298$ for $B\ge2$.

Each $r_i\le(k-1)/B$ and $\sum_i((k-1)/B-r_i)=B-1$.
Using $v(a_i)\ge.25$ on these deficits gives
$$
 M\le .298\rho-.25(B-1)/d,\qquad
 M_*-M\ge .001+.248(B-1)/d .
$$
Substituting each schedule into the preceding comparison yields
the stated bounds.
