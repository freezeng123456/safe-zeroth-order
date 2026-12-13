# One responsive query beats every private batch on a continuous family

At **128 dimensions and 64 paid calls with $c=.02$**, the two-stage policy below has worst expected gap **below .25451**. Every private fixed batch has worst expected gap **above .25482**. The class contains every interpolation between two radial profiles with different minimizer lengths, in every orientation. No direction or discrete profile label is supplied. This result concerns that class. The full 1-strongly convex, 4-smooth class at 128 remains open.

[Implementation](continuous.py) · Interval verification (archived path `continuum_check.py`) · Verified log (archived path `continuum.log`) · Profile definitions and batch lower bound (archived path `noise.md`) · Exact arithmetic helper (archived path `noise_check.py`) · Interval arithmetic helper (archived path `private_upper.py`)

## Model and mechanism

Use the constants and information pattern of the two-profile calculation (archived path `noise.md`). Write $A=.233$, $E=A+1/6$, $B=.541$, $h=1.5$, $C=h+3B=3.123$, and
$$
 \phi_A(t)=1.5[(t-A)_+^2-(t-E)_+^2],\qquad \phi_B(t)=1.5(t-B)_+^2 .
$$
For arbitrary fixed unit e, $q\in[0,1]$ and $|b|\le\delta=.02/\sqrt{128}$, let
$$
 f_q(x)=b+\|x\|^2/2-h e^\top x+(1-q)\phi_A(e^\top x)+q\phi_B(e^\top x).
$$
The free initial report at zero is zero. Paid errors bounded by $\delta$ may react to sites and earlier replies. Both sites and output stay in the unit ball. The class is closed under profile interpolation at each fixed e. The solver knows the family. The batch bound (archived path `noise.md`) uses just its endpoints and therefore remains valid.

The minimum occurs at $x_q=e[1+(C-1)q]/(1+3q)$, whose length is at least $C/4>B,E$. On this portion both profiles are quadratic. In clean gap units the exact interpolation formula is
$$
 L_q(x)=(1-q)L_A(x)+q L_B(x)-J(q),\qquad
 J(q)=2(1-C/4)^2\frac{q(1-q)}{1+3q}.
$$
The positive difference between the minimum of the mixture and the mixture of the minima supplies room for errors in the last scalar decision. When profiles share a minimizer this term is zero. See the [saddle equality](convexity.md) for that noiseless case.

## Algorithm

Let $\rho=.90$, $\sigma=.92$, $\bar\delta=.00177$, $D=.02079$. As before, use 63 Haar axes and set $z=\sum v_j(\rho^2/2-y_j)/(h\rho)$, $T=\|z\|$, $u=z/T$. At $T=0$ spend the last call at zero and return zero. Otherwise read y at $\sigma u$ and form
$$
 I=y-\sigma^2/2+h\sigma T,\quad
 U=\phi_A(\sigma(T+D))-h\sigma D-2\bar\delta+\sigma D/4,\quad
 V=\phi_B(\sigma(T-D))+h\sigma D+2\bar\delta.
$$
Use the weight and radius
$$
 \theta=\operatorname{clip}_{[0,1]}\frac{U-I}{\max(.001,U-V)},\qquad
 s=\min\left(1,\frac{T[1+(C-1)\theta]}{1+3T^2\theta}\right).
$$
Return $su$. The endpoints of the length formula are the projected optimizer of a shifted unit quadratic and that of the full-square extension of B. The weight interpolates their models. It need not estimate q without bias. The offset $\sigma D/4$ was chosen during deterministic sensitivity analysis to reduce premature saturation near the A decision. The uniform proof checks the resulting policy directly.

## Bounding the entire continuum

Let $m=\|Pe\|$ for the pilot projection P, $p=m^2$ and $l=e^\top u$. Define the norm W of the pilot bias from the A hinge alone, with components $\phi_A(\rho e^\top v_j)/(h\rho)$. On the pilot range $\phi_B\le\phi_A$ by substitution. Thus even with reacting errors
$$
 \|z-Pe\|\le D+W,\qquad
 (T-l)^2+p-l^2\le(D+W)^2.
$$
The proof uses $m\in[.503,.86]$, $W\le.06$ first. Here $l>0$, since the right side of the first inequality is smaller than m. With $d=T-l$ and any $w\ge W$, set $Z=(D+w)^2-d^2$. Then $\sqrt{p-Z}\le l\le m$.

Put $\Delta(x)=\sigma x/2-A/2-1/24-\phi_B(\sigma x)$. This uses the linear tail of A even if extrapolated. Since $\sigma l$ and $\sigma(T+D)$ exceed E on these boxes,
$$
 U-I\in q\Delta(l)-\sigma(d+D)+\sigma D/4+[-4\bar\delta,0],\qquad
 U-V=\Delta(T-D)-2\sigma D-4\bar\delta+\sigma D/4 .
$$
The second identity uses the linear expression at $T+D$. It is valid even for $\sigma(T-D)<E$. The concave function $\Delta$ reaches its maximum at $(B+1/6)/\sigma$.

For a chosen length s subtract the baselines
$$
 B_A(p)=(1-p)/2,\qquad B_B(p)=\frac{C^2(1-p)}{8(1+3p)} .
$$
Relax the A loss by extending the lower hinge square and the B loss by replacing its positive part with a full square. The resulting excess satisfies
$$
 L_q(su)-(1-q)B_A(p)-qB_B(p)\le (1-q)H_A+qH_B-J(q)
$$
with
$$
 H_A=\tfrac12[Z+(s-l)^2]+1.5(E-ls)_+^2,\quad
 H_B=\tfrac12\left[\frac{C^2Z}{(1+3l^2)^2}+
 (1+3l^2)\left(s-\frac{Cl}{1+3l^2}\right)^2\right].
$$
In the B calculation the exact cost of replacing p by $l^2$ has denominator $(1+3p)(1+3l^2)$, bounded below by $(1+3l^2)^2$. The two baseline means are $65/256$ and less than .253746, certified by the exact pilot calculation.

## Why the interval checks suffice

The computation partitions m into 192 bins, d into 24 for each bias bound and q into 160. Each box gives an interval for $\theta$. At fixed T the unclipped length is monotone in $\theta$ and both endpoint radii are in the ball on the retained boxes. The excess bound is convex in length. At fixed length it is also convex in q because J is concave. Thus after enclosing all compatible weights one can check both weight endpoints and both q endpoints. This does not discretize the unknown q to a finite set.

To limit cancellation, the checker sets $k=1+3T^2$, $j=1+3l^2$, $g=T(C-k)/(1+3\theta T^2)$ and uses
$$
 s-l=d+\theta g,\qquad
 s-Cl/j=Cd(1-3Tl)/(jk)-(1-\theta)g/k.
$$
The bound $Z$ uses the smallest absolute d in the box. Exact q is fixed across the random frame. Take the maximum over d and the expectation over m and W within each q interval, then maximize across q intervals.

### Conditional pilot tails

Conditional on m, a pilot coordinate divided by m has density $c(1-x^2)^{30}$, $c=62!/(4^{31}31!30!)$. For one A bias coordinate a, $a\le\rho m^2(x-v)_+^2$ at $v=A/(\rho m)$. For $k=2,4$ integrate the kth power of this bound. At $k=0$ integrate the probability of a positive coordinate bias. Substituting $x=v+(1-v)y$ yields
$$
 M_k=(\rho m^2)^k c(1-v)^{31+2k}
 \sum_{j=0}^{30}\binom{30}{j}(1+v)^{30-j}(1-v)^j
 \operatorname{Beta}(2k+1+j,31).
$$
The bounds increase in m, so evaluate at each upper bin edge. Conditional on a squared spherical coordinate, another squared coordinate is one minus the first, multiplied by an independent beta variable. Signs are independent. The conditional positive bias moments of the other coordinate therefore decrease as the first square increases. This gives the product upper bound on cross moments. Consequently
$$
 \Pr(W>0\mid m)\le63 M_0,\quad
 E[W^2\mid m]\le63M_2,\qquad E[W^4\mid m]\le63M_4+63\cdot62M_2^2 .
$$
At each cutoff use the minimum of one, the positive-bias probability bound and the two moment tail bounds. The cutoffs are $0,.002,.005,.01,.02,.035,.06$. Take a running maximum of the loss envelopes. Charge each increase only on the event W exceeds the preceding cutoff.

### Averaging and exceptions

The density of $p\sim\operatorname{Beta}(31.5,32.5)$ divided by the density of $\operatorname{Beta}(31,32)$ is at most $1.009\cdot2\sqrt{p(1-p)}$ by the half-integer beta formula. Upper-bound the bin masses with this factor and exact integer-parameter beta integrals. Shift the excess by .011 before weighting to keep it nonnegative, since $\sup J<.011$. Subtract the shift once after integration.

Off the grid or above the largest W cutoff charge 1.42 for the shifted excess. Each clean pilot coordinate before noise lies between two thirds and one times its true value in magnitude with the same sign. Thus $e^\top z\ge 2m^2/3-Dm$. A negative projection of the output requires $m<1.5D$ and always exceeds $-1.5D$. At such a lower endpoint the actual A and B losses are both below 1.4 for any length at most one. The mixture bound and shift give the charge. For m outside its range, use the first 62 and first 64 coordinates as stochastic bounds. The total exceptional charge is below .00009320.

The checker (archived path `continuum_check.py`) uses exact rational arithmetic for distribution constants, outward-rounded binary64 intervals for elementary operations and upward summation. It rechecks the fixed lower bound (archived path `noise_check.py`). It gives **.254509485** for the adaptive upper and **.254823584** for the batch lower, rounded outwards. The solver guarantee assumes real arithmetic. The fixed lower uses the noise allowance to hide small differences, so this result applies at the stated c.
