# A finite obstruction even with both projected axes

For the **.14 bridge** family, type 2 alone rules out a worst expected gap of
$2.5(R-0.0000045)$ in each dimension below, even with exact observations and unlimited rounds.
Here $R=.36^2-.33^2/7$ and $F=f/2.5$ is the normalized objective.
The table bounds the expected **normalized** gap less $R$ in millionths.
The same lower bounds apply at every allowed error level since zero noise is allowed.

| $d$ | Axial term at least | Side information saves at most | Net lower bound |
|---:|---:|---:|---:|
| 128 | 43.756 | 6.443 | 37.314 |
| 256 | 13.416 | 8.317 | 5.100 |
| 384 | 5.628 | 6.558 | −0.930 |
| 512 | 2.767 | 6.867 | −4.100 |

Columns are rounded outward separately. Run [small.py](small.py) with Python 3.
It uses integers and rational numbers throughout. Doubling the grid from 9,600 to
19,200 bins tightened the last column to 37.428, 5.167, −0.886 and −4.062.

## Why even an unrestricted output cannot help

Draw a Haar orthonormal pair $e,r$ before the algorithm's private coins. Give the
algorithm the type and both inner products on every paid query. Each call can thus
reveal one more orthonormal coordinate of both axes, with an arbitrary fresh
coordinate granted for a dependent query. Conditional on these coordinates the
unseen pair is rotation invariant in the complement. This follows inductively by
conditioning on each next direction selected from the transcript. Consequently
the Gram matrix of $Pe,Pr$ at rank $k=d/2$ has the fixed-subspace law, even for
fully sequential queries. Reflection of the complement preserves the posterior,
so convexity bounds the conditional risk of any output below by the risk at its
projection onto the observed span. Allow the best point in that whole span.
A lower bound averaged over the initial pair gives a worst fixed pair for any
randomized algorithm.

## Axial curvature and the side term

Write $a=.72$, $T=.36$, $b=.006$, $t=e^Tx$, $z=r^Tx$,
$F=\|x\|^2/2-\psi(t)-bH(t)\chi(z)$.
Use $\psi'=.642$ through .14, slope .6 to .27, then constant $a$ to .39,
then slope $-.4$. The gate $H$ equals $1-2u^2$ up to $u=1/2$,
$2(1-u)^2$ up to $u=1$ and zero beyond, with $u=|t-T|/.03$.
The odd clip has $\chi'=1$ through $|z|=.009$, decreasing linearly to zero at .033.

The Hessian of $\psi+bH\chi$ on the two axes has operator norm at most .6
almost everywhere. In the gate put $v=\min(u,1-u)$ and $y=\chi'$.
The absolute diagonal entries are bounded by $.56-.32y^2$ and $.25-.5v^2$,
and the absolute off-diagonal by $.8vy$. The determinant test follows from
$(.04+.32y^2)(.35+.5v^2)-.64v^2y^2\ge .006$.
Outside the gate only $\psi''$ contributes. Thus $f$ is 1-strongly convex
and 4-smooth. Its minimizer is $((.72+.4\cdot.39)/1.4)e$ in the unit ball.

Put $q=\|Pe\|^2\sim\mathrm{Beta}(d/4,d/4)$. With the side term removed,
the span optimum $x_0=(t_0/q)Pe$ minimizes
$(t-aq)^2/(2q)+D(t)$ up to a constant, where
$D(t)=\psi(T)+a(t-T)-\psi(t)$.
The omitted constant in the normalized gap is $R-a^2(q-1/2)/2$.
On the left, $D(t)\ge-.3(.27-t)_+^2$ since the bridge becomes linear
below .14. On the right the correction is $+.2(t-.39)_+^2$.
Minimizing each quadratic on its side bounds the axial contribution below by

$$
L(q)=\frac{.2(aq-.39)_+^2}{1+.4q}
     -\frac{.3(.27-aq)_+^2}{1-.6q}.
$$

The negative term matters. This certificate does not apply to a bridge ending at .33.

The gate and its derivative at $t_0$ equal those at $aq$. Both vanish off
the gate, and $t_0=aq$ inside. The value of the side term at $x_0$ averages to
zero by $r\mapsto-r$. Write $H,H'$ at $aq$, $\zeta=r^TPe$, and

$$
G=\|H'\chi(a\zeta)Pe+H\chi'(a\zeta)Pr\|^2.
$$

With $\Lambda=\lambda_{\max}([e,r]^TP[e,r])$, restricted strong convexity
bounds the additional improvement by $b^2G/[2(1-.6\Lambda)]$.
In millionths its expectation is at most the smaller of
$45\,\mathbb E G$ and $(18/.61)\mathbb E G+45(2.4)^2 p$.
Here $\sqrt G\le 1+.021(2/.03)=2.4$ and
$p=\min(1,12\Pr(q>.632))$ bounds $\Pr(\Lambda>.65)$.
Indeed, among twelve equally spaced unoriented lines in the two-axis plane,
one is within $\pi/24$ of the top eigenline. Its Rayleigh quotient is at least
$\Lambda-\sin^2(\pi/24)$, and each fixed line has the same beta law.

## Two scalar integrals suffice

For these Gram matrix expectations use the fixed-plane law established above. With this fixed plane, conditional on $e$, write $\zeta=\sqrt{q(1-q)}U$ where $U$ is a coordinate of a
uniform point on $S^{d-2}$. The conditional mean of $\|Pr\|^2$ given $q,U$
is $(1-q)U^2+(1-U^2)/2$, by decomposing $r$ along the normalized
$Pe-qe$ and the remaining $d-2$ directions. Pair $q$ with $1-q$.
The cross term in $G$ cancels, and both squared lengths average to $1/2$.
On the support $.358\le a\sqrt{q(1-q)}\le .36$.
Monotonicity and independence give

$$
\mathbb E G\le\tfrac12\left[
  \mathbb E(H')^2\,\mathbb E\chi(.36U)^2+
  \mathbb E H^2\,\mathbb E\chi'(.358U)^2\right].
$$

The script bounds the beta density and the density of $|U|$ proportional to
$(1-U^2)^{(d-4)/2}$ by endpoint extrema in each grid bin. Every piecewise integrand
breakpoint is a grid edge. The tail cutoff .632 includes the entire bin that it crosses. For the clip it subtracts a lower bound on
$.021^2-\chi^2$ from the cap squared. This deficit and the derivative both
vanish past $|U|=.1$. All rounding is directed, including the final
comparison to $-4.5$.
