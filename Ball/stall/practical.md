# A finite gap where two batches save several percent

At $d=240$ with 120 paid calls and $c=.02$, take a starting gap bounded by $D=.024$. Across **all quadratic spectra** in $[1,4]$, two batches guarantee a worst expected gap below $.0232104$. Every safe private fixed batch has worst expected gap above $.02389584$. The guarantee survives nonlinear perturbations, with a smaller margin. The proof uses typical projections in a randomly chosen plane.

The change in starting gap matters. These results do not imply a crossover in dimension at fixed $D=.00648$ from the [128-dimensional comparison](all_quad.md). Nor do they compare algorithms without the safety condition.

## Game and results

Fix a 1-strongly convex function on $\mathbb R^d$ with 4-Lipschitz gradient and unconstrained minimizer in the closed unit ball before drawing private randomness. Supply $y(0)=0$. Allow absolute errors up to $\delta=c/\sqrt d$ at all sites, including zero. Subsequent errors may use previous queries, replies and the present query. Allow $k=\lfloor d/2\rfloor$ paid values in the ball. Require a ball-valued output $X$ satisfying $f(X)\le f(0)$ on every run, including stationary starts.

For scoring, restrict $\Delta=f(0)-\min f\le D$ and impose the local condition below. Write $W$ for worst expected final clean gap over the scored functions and allowed errors. The table reports bounds on $100(D-W)/D$, measured in percent of the gap budget. For a fixed algorithm this need not equal the least percentage progress at an individual starting point.

| Dimension, calls, $D$ | Every fixed design | Two batches, $L=0$, $R=1$ | $L=0$, $R=.34$ | $L=.25$, $R=.34$ | $L=.5$, $R=.34$ | $L=1$, $R=.27$ |
|---|---:|---:|---:|---:|---:|---:|
| 192, 96, .022 | < .452 | > 1.82 | > 1.14 | > .69 | — | — |
| 240, 120, .024 | < .434 | > 3.29 | > 2.66 | > 2.25 | > 1.75 | > .78 |
| 256, 128, .024 | < .298 | > 3.50 | > 2.87 | > 2.46 | > 1.96 | > .99 |

[Rational verification](practical_check.py) · [Log](practical_check.log). A dash means the bounds do not separate the designs. The fixed bound holds for every column. All two-batch columns with the same $R$ use the same policy. None requires the true gap, spectrum or $L$.

The scoring condition controls only the part of the gradient that is even under reflection about the starting point. For $\|x\|\le R$, require
$$
 \left\|\frac{\nabla f(x)+\nabla f(-x)}2-\nabla f(0)\right\|
 \le \tfrac L2\|x\|^2.
$$
It holds if the Hessian is $L$-Lipschitz in operator norm there, by integrating along both segments. For $L=0$ it includes every quadratic and every function equal to a linear term plus an even function on that ball. The even part may be anisotropic and nonlinear. The fixed lower bound already uses a quadratic. Therefore restricting the $L=0$ result to quadratics alone preserves both bounds.

## How often a run improves

For $L=0$, $R=1$ and **starting gap exactly $D$**, the following probabilities hold uniformly over scored functions and allowed errors. These are lower bounds for the two-batch policy, except for the final column. There, every fixed batch has some scored quadratic and admissible field with improvement probability below the stated bound. All policies satisfy the same safety requirement.

| Dimension | Any improvement | Saving more than $1\%$ of $D$ | Saving more than $3\%$ of $D$ | Fixed batch, any improvement |
|---|---:|---:|---:|---:|
| 192 | > 82.30% | > 62.53% | > 20.98% | < .452% |
| 240 | > 98.43% | > 91.97% | > 51.84% | < .434% |
| 256 | > 99.19% | > 94.74% | > 57.95% | < .298% |

For example, at dimension 240 at most 8.03% of runs miss a 1% saving in this class. The claim is specific to $\Delta=D$. A start at the optimum forces every safe policy to stay put.

## Policy and safety

Use $n=\lfloor(k-2)/2\rfloor$ orthonormal Haar axes $w_i$ and read both signs of $Rw_i$ in the first batch. Let
$$
 Z=\sum_{i=1}^n \frac{y(-Rw_i)-y(Rw_i)}{2R}w_i,\quad
 v=Z/\|Z\|,\quad h=\sqrt{8\delta/3},\quad B_0=\sqrt{6\delta}.
$$
Use $v=w_1$ for a zero estimate. Assume $0<h\le R\le1$ and $n\ge1$. In batch two read $\pm hv$ and return
$$
 m=\left(\frac{y(-hv)-y(hv)}{2h}-\frac\delta h-\frac{3h}4\right)_+,
 \qquad X=\ell v,\qquad \ell=\min\{m/2,B_0/4\}.
$$
The count is $2n+2\le k$, with equality in the table. The cap lets the step approach the largest length certified safe when the apparent slope is small.

Write $g=-\nabla f(0)$, $q=g^\top v$. Using the upper Taylor bound at $-hv$ and the lower one at $hv$ gives $q\ge m$ when $m>0$. Since $B_0=3h/2$, $\ell\le 3/8$. Clean decrease is at least $\ell(q-2\ell)\ge0$. These claims use only the full safety assumptions.

## Finite projection and noise bounds

For a scored function write
$$
 F_r(u)=\frac{f(-ru)-f(ru)}{2r}-g^\top u .
$$
Its derivative with respect to $u$ has norm at most $Lr^2/2$ on the unit sphere by the scoring condition. Integrating the same condition along the line through $u$ gives $|F_r(u)|\le Lr^2/6$. Hence
$$
 m\ge(q-B)_+,\qquad B=2\delta/h+3h/4+Lh^2/6=B_0+Lh^2/6 .
$$
For the pilot, each $F_R(w_i)$ has mean zero by oddness. Spherical Poincaré bounds its second moment by $L^2R^4/[4(d-1)]$. This follows by expanding a mean-zero function on the sphere in spherical harmonics, whose positive Laplacian eigenvalues start at $d-1$. For $P$ the pilot projector, orthogonality and the $L^2$ triangle inequality give
$$
 \mathbb E\|Z-Pg\|^2\le A=n\left(\frac\delta R+
               \frac{LR^2}{2\sqrt{d-1}}\right)^2.
$$
No independence of errors or axes is assumed. The pilot radius minimizing this bound is $(\delta\sqrt{d-1}/L)^{1/3}$ clipped to $[h,1]$, using 1 at $L=0$.

For $q\ge B$ we have $\ell\le q/4$, so $\ell(q-2\ell)$ increases with $\ell$ up to the chosen length. If $q-B\le B_0/2$, substituting $(q-B)/2$ gives $B(q-B)/2\ge(q^2-B^2)/5$ since $q\le1.5B$. Otherwise $\ell=B_0/4$ and the decrease is at least $B_0^2/4$. With safety elsewhere,
$$
 f(0)-f(X)\ge \frac15\min\{q_+^2-B^2,\,5B_0^2/4\}.
$$

Put $p=\|Pg\|^2/\|g\|^2$, using any fixed unit direction when $g=0$. It has the $\operatorname{Beta}(n/2,(d-n)/2)$ law. Distance from $Pg$ to the ray through $v$ gives $q_+^2\ge\|Pg\|^2-\|Z-Pg\|^2$. Strong convexity gives $\|g\|^2\ge2\Delta$. Substitute $2\Delta p-\|Z-Pg\|^2$ for $q_+^2$ in the previous display. The loss from truncating the resulting expression inside the minimum is at most $2D(p-t)_+$ where
$$
 t=\frac{9B_0^2}{8D}.
$$
For any integer $r\ge2$ the maximum of $(x-t)_+/x^r$ over $x>0$ is $(r-1)^{r-1}/(r^rt^{r-1})$. Thus
$$
 \mathbb E(p-t)_+\le T=
 \frac{(r-1)^{r-1}}{r^rt^{r-1}}\prod_{i=0}^{r-1}\frac{n+2i}{d+2i}.
$$
The upper bound on final gap increases with $\Delta$, since its coefficient is $1-2n/(5d)$. Taking $\Delta=D$ proves
$$
 \boxed{\frac{D-W}{D}\ge
 \frac{2D(n/d-T)-A-B^2}{5D}.}
$$
The checker uses $r=20$. This formula separates the price of paired directions and confirmation calls through $n/d$, the pilot error $A$, the confirmation penalty $B^2$, and the loss from the capped step through $T$.

**Tail calculation.** For $L=0$ and $R=1$, the pilot error satisfies $\|Z-Pg\|^2\le n\delta^2$ on every run. At $\Delta=D$ the capped decrease bound guarantees savings greater than $\eta D$ whenever
$$
 0\le\eta D<B_0^2/4,\qquad
 p> t_\eta=\frac{6\delta+5\eta D+n\delta^2}{2D}.
$$
In each row $n$ is odd and $d$ is even. Projecting onto just the first $n-1$ axes gives a smaller squared projection with law $\operatorname{Beta}(a,b)$, $a=(n-1)/2$, $b=(d-n+1)/2$. Keep all $n$ errors in $t_\eta$. With $N=a+b-1$ the probability is bounded below by $\sum_{j=0}^{a-1}\binom Nj t_\eta^j(1-t_\eta)^{N-j}$, using the integer beta survival identity. The fixed column follows from the movement bound below.

## Fixed design obstruction using sums of two chords

Use the same stationary interpolation construction as in [the transverse bound](transverse.md), with two changes. Set the stationary offset to zero. Test the individual sums needed by the proof, which costs a spherical cap for each sum. Testing their entire containing planes gives weaker constants here.

Let $0<e<\delta$, $M=1.5$, $\gamma=\sqrt{2D}\le1$ and take a unit vector $u$. Write $x=tu+s$, $s\perp u$. Use the scored quadratic
$$
 f(x)=t^2/2+1.25\|s\|^2-\gamma t,\qquad
 y(x)=t^2/2+1.25\|s\|^2+b(t),
 \qquad b(t)=\operatorname{sign}(-\gamma t)(|\gamma t|-e)_+ .
$$
This fixed field is admissible, the minimizer is $\gamma u$ and $\Delta=D$. Write $x_0=0$ and label the fixed paid sites $x_1,\ldots,x_k$. Set
$$
 L_1^2=2Me,\quad L_2^2=3.732Me,\qquad c_a=L_a/\sqrt{2D+L_a^2}\quad(a=1,2).
$$
Require $u^\top x_i\le c_1\|x_i\|$ at each paid site and
$$
 u^\top y\le c_2\|y\|,\qquad y=x_j+x_l-2x_i
$$
for $1\le i\le k$, $j,l\in\{0,\ldots,k\}\setminus\{i\}$, $j\le l$. Repetition $j=l$ is included. Equivalently $\gamma u^\top y\le L_2\|(I-uu^\top)y\|$. Only the indicated sign of each sum is needed.

For completeness set $w_0=0$, $w_j=b(t_j)+e$ at paid sites. In $u^\perp$ define
$$
 G(z)=\min_j\{w_j+M\|z-s_j\|^2/4\},\qquad
 H(s)=\sup_z\{G(z)-M\|z-s\|^2/2\}.
$$
The unique maximizer $z(s)$ satisfies $\|\Delta z\|^2\le2\langle\Delta z,\Delta s\rangle$ by convexity of $M\|z\|^2/4-G(z)$. Hence $\nabla H=M(z(s)-s)$ is $M$-Lipschitz. The first test gives $G(0)=0$ since for $b(t_j)<0$,
$$
 w_j+M\|s_j\|^2/4\ge2e-L_1\|s_j\|+M\|s_j\|^2/4\ge0.
$$
Index zero forces $H(0)=0$ and $\nabla H(0)=0$. Retaining index $i$ gives $H(s_i)\le w_i$.

Fix a paid $i$. For any probability distribution on the indices let $J$ have this law, $r_j=s_i-s_j$, $Z_j=\gamma(t_j-t_i)$, $D_j=w_i-w_j$ and $C=\mathbb E\|r_J\|^2+\|\mathbb E r_J\|^2$. The [dual formula](transverse.md#dual-formula-and-two-chord-bound) gives $w_i-H(s_i)=\max(\mathbb E D_J-M C/4)$ over these laws.

Make paid indices with $D_j>0$ active. There $D_j\le Z_j$ by monotonicity and unit Lipschitz continuity of soft thresholding. If $b(t_i)>0$, also activate index zero, for which $D_0=Z_0$. Otherwise leave index zero inactive, with $D_0\le e$. No active set includes $i$.

Let $\beta$ be active mass. Given activity of positive mass, let $A_1$ and $m_1$ denote the conditional second moment and mean of $r_J$. For independent conditional draws $J,K$, the sum test and Cauchy–Schwarz give
$$
 2\mathbb E[Z_J\mid\mathrm{active}]\le L_2\sqrt{2(A_1+\|m_1\|^2)} .
$$
Minimizing the inactive contribution over its conditional mean gives $C\ge\beta A_1+\beta^2\|m_1\|^2/(2-\beta)\ge\beta(A_1+\|m_1\|^2)/(2-\beta)$. Completing the square and including the inactive mass yields
$$
 \mathbb E D_J-M C/4\le e(1-\beta)+\beta(2-\beta)L_2^2/(2M)
 \le e\left(1+\frac{(2\cdot1.866-1)^2}{4\cdot1.866}\right)<2e .
$$
This also holds for $\beta=0$. Thus the stationary function $t^2/2+1.25\|s\|^2+H(s)$ fits all reports with strict slack and has curvature in $[1,4]$. Safety forces output zero. Even expected safety on stationary functions suffices, by the [countable dense clipping argument](span.md#a-single-field-hides-many-transcripts) applied to stationary restrictions on the closed ball.

Draw $u$ uniformly independently of the batch. For any nonzero fixed vector, the one-sided cap has probability at most
$$
 C_d(c)=\sqrt{\frac{d-1}{2\pi}}\frac{(1-c^2)^{(d-1)/2}}{(d-1)c}.
$$
Indeed the coordinate density constant is $\Gamma(d/2)/(\sqrt\pi\Gamma((d-1)/2))$, bounded by the displayed prefactor by Cauchy–Schwarz on the gamma integral. Integrate $(1-x^2)^{(d-3)/2}$ with the extra factor $x/c$ over $[c,1]$. Union bounding and averaging over the private tape gives some fixed orientation with movement probability at most
$$
 U=k C_d(c_1)+\frac{k^2(k+1)}2 C_d(c_2).
$$
All gaps are nonnegative and staying at zero costs $D$, so $(D-W)/D\le U$ for every fixed design. The checker takes $e$ at most $.99999\delta$ using a rational lower bound on $\delta$.
