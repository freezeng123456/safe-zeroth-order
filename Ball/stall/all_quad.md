# A strict 64-call feedback advantage across all quadratic spectra

At $d=128,\ k=64,\ \delta=.02/\sqrt{128}$ define $D=.00648$. Give report zero at zero, with all absolute errors at most $\delta$. The objective is fixed before private draws. An error may react to all queries and answers so far including the current site. Paid sites and output must be in the unit ball.

**Safety.** On every 1-strongly convex, 4-smooth function with minimizer in the unit ball require that the output never increase the clean starting value. The lower bound also holds for safety only in expectation on stationary instances.

**Scoring.** Take worst expected final clean gap over all quadratics with spectrum in $[1,4]$, initial gap $\Delta\le D$, and all allowed errors. Any orientation, spectrum, linear term and initial offset consistent with the assumptions are permitted. The gap and quadratic restrictions are for scoring only.

| Design | Bound on worst expected final gap |
|---|---:|
| Every private fixed batch, arbitrary decoder | $>D-2.52\cdot10^{-26}$ |
| [Two batches](all_quad.py), 31 paired slopes and two late values | $<D-1.18\cdot10^{-23}$ |
| Any number of batches | $>.00647846$ |

The first row is the [single stationary alternative](cone.md). The third is the [hidden soft direction](span.md). The second row gives a strict finite separation, far below double precision when subtracted from $D$. Its size does **not** establish a practically useful uniform gain. [Rational verification](all_quad_check.py) · [Log](all_quad_check.log).

## Algorithm and protection on general functions

Read at the endpoints $\pm w_i$ of 31 orthonormal Haar axes. Let $P$ project onto their span and set
$$
 Z=\sum_i \frac{y(-w_i)-y(w_i)}{2} w_i,\qquad v=Z/\|Z\|.
$$
On a zero estimate use $v=w_1$. In the second batch read at $-av,bv$ with $a=.052$ and $b=.090$. Return $X=(m/4)v$ for
$$
 m=\left(\frac{y(-av)-y(bv)-2\delta-2a^2+b^2/2}{a+b}\right)_+ .
$$
For $g=-\nabla f(0)$ and $q=g^\top v$, the two Taylor bounds imply $m\le q$ whenever $m>0$. Then $q\le4$ by smoothness and the minimizer bound. The step is feasible and decreases the value by at least $qm/4-m^2/8\ge qm/8$. If $m=0$ it stays put. These statements hold regardless of the pilot, query dependence and noise correlation.

## A projection event robust to malicious errors

Suppose $\Delta\ge D_0=.006479$, since smaller gaps already satisfy the upper bound by safety. Write $f(x)=f(0)-g^\top x+x^\top Hx/2$, $e=g/\|g\|$ and
$$
 \rho=\|g\|^2/(2\Delta)=1/(e^\top H^{-1}e)\in[1,4].
$$
Central differences cancel the entire quadratic form. Thus $\|Z-Pg\|\le\sqrt{31}\delta$. For $p=\|Pe\|^2$ write
$$
 w=Pe/\sqrt p=\sqrt p\,e+\sqrt{1-p}\,\xi .
$$
Here $p\sim\operatorname{Beta}(15.5,48.5)$ and $\xi$ is uniform on the sphere in $e^\perp$, independently of $p$ by rotational invariance. Let $z$ be the unit direction of the component of $He$ orthogonal to $e$, with any fixed unit fallback there.

Consider the event
$$
 .720\le p\le .724,\qquad -.24\le z^\top\xi\le-.21 .
$$
Its two independent probabilities exceed $3.3\cdot10^{-16}$ and $.003$ respectively. The [check](all_quad_check.py) bounds each density by its smaller endpoint on the interval, using $\pi<22/7$. These conditions involve only the objective and the private axes.

On this event write $v=w\cos\theta+j\sin\theta$ with unit $j$ in the pilot span orthogonal to $w$, hence orthogonal to $e$. The error is smaller than $\|Pg\|$, so the cosine is positive. Distance from $Pg$ to the ray of $Z$ gives
$$
 \sin^2\theta\le\frac{31\delta^2}{2D_0p},\qquad
 \sin\theta<.103,\quad\cos\theta>.99,\quad
 p'=(e^\top v)^2=p\cos^2\theta>P_0=.712 .
$$
The orientation condition supplies enough slack even if the error tilts the estimate in the least favorable direction. Indeed $z^\top v\le-.21\sqrt{1-p}\cos\theta+\sin\theta<0$. Therefore the mixed term of $v^\top Hv$ between $e$ and $e^\perp$ is nonpositive.

## Curvature along the ray

For $1\le x\le4$ one has $x\le5-4/x$. Spectral calculus yields $e^\top He\le5-4/\rho$. Hence
$$
 h=v^\top Hv\le p'(5-4/\rho)+4(1-p')\le4+P_0(1-4/\rho),\qquad
 q\ge Q\sqrt\rho,\quad Q=\sqrt{2D_0P_0}>.096.
$$
The direction of the longer probe matters. As $b>a$, substituting the upper bound on $h$ in the two-point penalty gives
$$
 m\ge q-\frac{4\delta+(4-h)a^2/2+(h-1)b^2/2}{a+b}
 \ge Q\sqrt\rho + K/\rho-C,
$$
where $K=2(b-a)P_0$ and $C=(4\delta+1.5b^2)/(a+b)+(b-a)P_0/2$. By the arithmetic-geometric mean inequality on two equal halves of $Q\sqrt\rho$ and $K/\rho$, the last expression is at least $3(Q^2K/4)^{1/3}-C>.001$ uniformly in $\rho$. Multiplying the event probability by $.096\cdot.001/8$ gives an expected decrease greater than $1.18\cdot10^{-23}$. Outside the event safety suffices.

## What this answers

The loss of independent directions to paired slopes can be justified even in 128 dimensions when a stationary start must always be protected. The argument pays for a rare projection event, so it predicts no observable advantage at the minimax bound in a routine benchmark. On nearly isotropic functions the [simplex method](narrow.md) has a much larger guarantee. Whether the same strict separation holds when scoring the whole smooth class on this gap range remains open.
