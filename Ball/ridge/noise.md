# At the experimental noise level a final profile check can pay for itself

At **128 dimensions, 64 paid calls and $c=.02$**, a two-batch algorithm has worst expected gap **below .25460** while every private fixed batch has worst expected gap **above .25480** on the family below. No reference direction is supplied. This construction has two possible radial profiles and different minimizer lengths. It does not establish the corresponding ordering over all smooth strongly convex functions.

[Solver](classifier.py) · [Rational verification](noise_check.py) · Output (archived path `noise.log`) · Earlier two-profile comparison (archived path `README.md`)

## Model

Write $h=1.5$, $A=.233$, $E=A+1/6$, $B=.541$, $C=h+3B=3.123$. An arbitrary unit e, type i and offset b are fixed before the private randomization. For $s=e^\top x$ define
$$
 f_i(x)=b+\tfrac12\|x\|^2-hs+\phi_i(s),\qquad
 \phi_A(s)=1.5[(s-A)_+^2-(s-E)_+^2],\quad
 \phi_B(s)=1.5(s-B)_+^2 .
$$
Both are 1-strongly convex and 4-smooth. Their minimizers are e and $(C/4)e$ respectively. Give a free zero at the origin, so $|b|\le\delta=.02/\sqrt{128}$. At every paid call an error of magnitude at most $\delta$ may depend on the current site and preceding reports. All sites and outputs lie in the closed unit ball. Score clean gap to that type's minimizer. Both learners know the constants.

## Why one batch is limited

Choose e uniformly, independently of type B with probability $q=.365$ and type A otherwise. Use $b=-\delta$. Relative to the start replace the hinge contribution by $(\phi_i(s)-2\delta)_+$ in the paid report. This gives error $\delta-\min(2\delta,\phi_i(s))$. Through $\tau=.2815$ both reports are identical.

Condition on the private tape and grant the projection of e onto a 64-plane containing all sites. Call its squared length p. Reveal the type on the event that any site has scalar projection greater than $\tau$. This event is determined by the granted coordinates, so the type remains independent otherwise. Conditional on p the projection direction is uniform on the 64-dimensional sphere of directions. With $c_{64}=4^{31}/(\pi\binom{62}{31})$, a union and spherical tail bound gives
$$
 P_{\rm hit}(p)\le\min\left(1,\frac{64 c_{64}\sqrt p}{63\tau}(1-\tau^2/p)_+^{31}\right).
$$
Use zero at $p=0$. This includes arbitrary dependent site choices made without paid observations.

Conditional symmetry and convexity allow restricting the output to a multiple of the granted projection. Lower-bound the type A gap by $\|x-e\|^2/2$ and use the actual type B gap. For any type B probability v, minimizing this relaxed average over an unrestricted scalar multiplier gives
$$
 H_v(p)=\frac{1-v}{2}+v\left(\frac{h^2}2-\frac38(h-B)^2\right)
 -\frac{p m^2}{2}+\frac{1.5v(mp-B)_+^2}{1+3vp},
 \qquad m=1+v(h-1).
$$
All three functions $H_q,H_1,H_0$ decrease in p. Equivalently, with a fixed length the scalar signal increases and each loss decreases as the projection grows. Thus the lower bound on risk is the expectation of
$$
 (1-P_{\rm hit})H_q+P_{\rm hit}[(1-q)H_0+qH_1].
$$
Replacing the hit probability by its upper bound can only decrease this expression. The checker uses exact masses of $p\sim\operatorname{Beta}(32,32)$ on 8,192 equal bins. It evaluates each decreasing H and the increasing probability bound at the right edge, using $\pi>3$ and $\sqrt p\le(p+.49)/1.4$. The resulting **.25482358** lower bound holds also for randomized designs.

## Two batches

Take 63 orthogonal Haar axes $v_j$, $\rho=.90$, $\sigma=.92$, $D=.02079$, $\bar\delta=.00177>\delta$. Form
$$
 z=\sum_{j=1}^{63} v_j\frac{\rho^2/2-y_j}{h\rho},\qquad T=\|z\|
$$
from reports at $\rho v_j$. If $T=0$, query zero and return zero. Otherwise read y at $\sigma z/T$. Select A exactly when
$$
 y-\sigma^2/2+h\sigma T>2\bar\delta+h\sigma D+\phi_B(\sigma(T-D)).
$$
For A return $z/\max(1,T)$ and for B return $Cz/(1+3T^2)$. The latter has norm at most $C/(2\sqrt3)<1$. The pilot noise vector has norm at most $2\delta\sqrt{63}/(\rho h)<D$. This bound uses the exact $\delta$, not its rounded upper bound.

### Classification

Let $q_0=Pe$ be the pilot projection, $m=\|q_0\|$, $p=m^2$, $u=z/T$. For B the pilot hinge vanishes except with probability at most 63 times the sphere upper tail at $B/\rho$. On this good event $|e^\top u-T|\le D$. The function $v\mapsto -h\sigma v+\phi_B(\sigma v)$ decreases for $v\le1$. The B statistic therefore never exceeds the threshold.

For A use the event $m\in[.503,.86]$ and $\max_j(e^\top v_j)/m\le .625$. The norm of the hinge contribution in z is then at most
$$
 b(m)=\phi_A(.625\rho m)/(.625\rho h).
$$
Indeed $\phi_A(x)/x$ increases for $x>0$. Each noiseless coordinate is a factor in $[2/3,1]$ times its true value. Thus $m-D-b(m)\le T\le m+D$ and $e^\top u\le T+D+b(m)$. Use monotonicity of the type A signal and $\phi_A(x)\ge x/2-A/2-1/24$. A sufficient condition to classify A is
$$
 J(T)=T/2-(A/2+1/24+4\bar\delta)/\sigma
       -2.5D-\phi_B(\sigma(T-D))/\sigma > b(m).
$$
J is concave. The function $b(m)$ is convex with derivative between 0 and $1/3$. J is increasing on the range of the lower endpoint, since $\sigma(.86-2D-b(.86))<B+1/6$. Therefore the margins at both T endpoints are concave in m. At the four corners the minimum certified margin is above .00286.

The excluded probability is below .00006329. Bound its lower length tail by retaining only 62 coordinates, its upper by retaining 64. The relative coordinate uses a 63-dimensional spherical tail, dominated by the corresponding 62-dimensional tail. In any excluded A case the returned point has gap below 1.4. Indeed $e^\top z\ge 2m^2/3-mD$ and the output is along z, so a negative scalar projection requires $m<1.5D$. Hence the scalar projection is at least $-1.5D$. Use the upper gap formula below. The checker charges 8 for excluded B cases.

### Effect of errors and finite radii

For type A let W be the norm of the pilot hinge bias. With $x_0=A/\rho$, the spherical density at $x_0$ is at most $M=4^{63}(1-x_0^2)^{62}/(3\binom{126}{63})$. Its log derivative is $-125x/(1-x^2)$, so its right tail is bounded by an exponential with rate $L=125x_0/(1-x_0^2)$. Since $\phi_A(v)\le1.5(v-A)_+^2$,
$$
 E W^2\le63\rho^2\cdot24 M/L^5 < .00125^2 .
$$
For the A decision, $\|x-q_0\|\le D+W$ by projection. Its gap is at most $\|x-e\|^2/2+1.5(E-e^\top x)_+^2$. The first term has mean at most $65/256+(D+.00125)^2/2$. The positive part in the second has root mean square bounded by
$$
 \sqrt{E_p (E-p+D\sqrt p)_+^2}+.00125 < .01373+.00125 .
$$
Use $\sqrt p\le(p+.36)/1.2$ and stochastic domination of $\operatorname{Beta}(31,33)$ by p. The resulting truncated quadratic integral reduces to three beta CDFs.

For B replace the positive part by a full square, which agrees at the minimum. The optimal projected point is $C q_0/(1+3p)$, with gap $C^2(1-p)/(8(1+3p))$. On the good event let $z=q_0+\eta$, $\|\eta\|\le D$. The squared error of the B decision in the metric $I+3q_0 q_0^\top$ is at most
$$
 \frac{C^2 D^2(1+1.5D)^2}{(1+3T^2)^2}.
$$
After extracting $C/(1+3T^2)$ the perpendicular error is unchanged. In the parallel coordinate the metric-scaled error is $[(1-3p)\eta_\parallel-3\sqrt p\|\eta\|^2]/\sqrt{1+3p}$. Its linear multiplier has modulus at most one and its quadratic multiplier at most 1.5. The excess is half this squared metric error. Use $T\ge.5-D$ for $p\ge.25$ and bound the remaining probability by the 62-coordinate CDF. The mean of the unperturbed projected gap is enclosed by the first eight geometric terms about $p=.5$ and the eighth-moment remainder using $1+3p\ge1$.

The [exact checker](noise_check.py) gives upper bounds .254575 for A and .254532 for B. The comparison is uniform over reacting errors at the stated noise allowance. The lower bound uses that allowance to hide part of the hinge and does not establish the same separation for smaller c.
