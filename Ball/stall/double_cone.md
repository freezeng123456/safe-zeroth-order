# A fixed-batch obstruction from two smooth cones

At $d=128$, $k_{\rm calls}=64$, $\delta=.02/\sqrt{128}$ and $D=.02592$, every private fixed design safe on the [full class](window.md#game) has a scored instance of gap $D$ and a fixed error field on which
$$
 \Pr(X\ne0)<.000044,\qquad
 \mathbb E[f(X)-\min f]>(1-.000044)D.
$$
Thus a full-class adaptive guarantee of **.0044%** of $D$ would suffice for a separation. This construction uses a nonlinear scored objective. The [quadratic comparison](window.md) retains its own bound.

[Rational checks](double_cone_check.py) · [Log](double_cone_check.log)

## Matching on a cone

Scale physical points by $x_{\rm physical}=\sqrt{2D}\,x$ and values by $f_{\rm physical}=2D f$. Decompose $x=te+s$, $r=\|s\|$, for a unit vector $e$ and $s\perp e$. Write $q(x)=\|x\|^2/2$. Set
$$
 l=.4645,\quad b=1.035,\quad k=.115,\quad C=1/(b+k),\quad
 m=\frac{3}{2(1+b^2)},\quad M=\frac{3}{2(1+k^2)} .
$$
First define two functions on $|t|\le lr$. Their global extensions are given below.
$$
 F(x)=q(x)+H(r-bt),\qquad f(x)=q(x)-t+G(r+kt),\qquad
 H(z)=\sup_{0\le \rho\le C}\{\rho z-\rho^2/(4m)\}.
$$
Here $F$ will be stationary and $f$ will have minimizer $e$ and gap $1/2$. To choose $G$, fix $z=r+kt$. The allowed interval for $t$ is $[-wz,yz]$ with $w=l/(1-kl)$ and $y=l/(1+kl)$. On it $H(z-(b+k)t)+t$ is nondecreasing because $H'\le C$. Its values at the two ends are
$$
 T_-(z)=H((1+b l)z/(1-k l))-w z,\qquad
 T_+(z)=H((1-b l)z/(1+k l))+y z .
$$
The upper endpoint equals $a z^2+y z$ until $u=(C-y)/(2a)$ and the lower equals $c z^2-w z$ until $v=(C+w)/(2c)$, where
$$
 a=m((1-b l)/(1+k l))^2,\qquad c=m((1+b l)/(1-k l))^2 .
$$
After their respective transitions both equal $Cz-C^2/(4m)$. Thus the common cap on slopes cancels the axial tilt at large radii.

Take
$$
 z_0=\frac{y+2Mk}{2(M-a)},\quad
 B=\frac{(y+2Mk)^2}{4(M-a)}-Mk^2,\quad
 A=Mk^2+\frac{(w-2Mk)^2}{4(c-M)} .
$$
Here $0<a<M<c$ and $k<z_0<v<u$. Set $G(z)=M(z-k)_+^2$ for $z\le z_0$ and $G(z)=T_+(z)-B$ thereafter. The values and derivatives match at $z_0$, so $G$ is convex and $2M$-smooth with slopes in $[0,C]$.

We have $T_+-G\le B$. On $[k,z_0]$ this follows by completing the square at $z_0$, and on $[0,k]$ by monotonicity. To check $G-T_-\le A$ use the following four ranges.

- Through $k$ the difference is at most $w^2/(4c)\le A$.
- From $k$ to $z_0$ the difference equals $(M-c)z^2+(w-2Mk)z+Mk^2$, bounded by $A$.
- From $z_0$ to $v$ the difference is at most $(w+y)^2/(4(c-a))-B\le A$.
- From $v$ onward $T_-'=C\ge G'$, so the difference cannot increase.

Consequently $-A\le F-f\le B$ throughout the cone. In physical units shift $F$ by $D(A-B)$, leaving $f$ unchanged. The shift has magnitude below $\delta$ and the resulting difference has magnitude at most $D(A+B)<2\delta$.

## Global extensions

The transverse norm can cause a cusp on the axis if used directly. For $(L,\alpha)=(H,-b)$ or $(G,k)$ let $J=L^*$ be its scalar convex conjugate. Replace $L(r+\alpha t)$ globally by
$$
 U(x)=\sup_{\|w'\|\le\rho\le C,\ w'\perp e}
 \left\{ w'^\top s+\alpha\rho t-\frac{\|w'\|^2-\rho^2}{6}-J(\rho)\right\}.
$$
Since $L$ is convex and $3/(1+\alpha^2)$-smooth, $J(\rho)-(1+\alpha^2)\rho^2/6$ is convex, by the [conjugate argument](fit.md#global-construction). The objective subtracted in this supremum is therefore $1/3$-strongly convex in the dual variable $w'+\alpha\rho e$ on a closed convex set. Thus $U$ is convex and 3-smooth. Adding $q$ and the indicated affine term preserves the required curvature bounds.

For fixed $\rho$ the maximizing $w'$ has norm $\min(3r,\rho)$ and points along $s$ when nonzero. On $\rho\le3r$ the expression reduces to $\rho(r+\alpha t)-J(\rho)$. On $\rho>3r$ its derivative in $\rho$ is at most
$$
 \alpha t-\alpha^2\rho/3-\eta,\qquad
 \eta=0\text{ for }H,\quad \eta=k\text{ for }G .
$$
Indeed $J'_+(0)=\eta$ and $J$ has the strong convexity above. This derivative is negative on the cone by $b>l$ for $H$, and by $t\le lr<l C/3<1$ for $G$. The scalar expression $\rho(r+\alpha t)-J(\rho)$ has an even smaller derivative there. Hence the extensions reproduce both scalar formulas on the cone.

At zero both maximizers vanish and both objectives equal zero. For the extension of $G$ at $x=e$ the expression is at most $k\rho-\alpha^2\rho^2/6-k\rho\le0$, attained at $\rho=0$. Thus $f(e)=-1/2$ and $\nabla f(e)=0$. The physical minimizer has norm $\sqrt{2D}<1$.

## Probability bound

Give both objectives report zero at zero and their physical midpoint at every nonzero point in the cone. Elsewhere use their respective clean values. These are fixed admissible fields. Safety even in expectation forces zero output almost surely on $F$. Couple the private tapes. The scored run also returns zero whenever all sites stay in the cone, up to a null set.

For a uniform $e$ independent of a fixed design, a nonzero site leaves the cone only if a uniform spherical coordinate has magnitude above $\sqrt p$, where $p=l^2/(1+l^2)>.17746$. The two-sided spherical cap bound, summed over 64 sites, is
$$
 128\,\frac{4^{63}(63!)^2}{\pi (126)!}\frac{(1-p)^{63}}{127l}<.000044 .
$$
This integrates the positive tail using the factor $x/\sqrt p\ge1$, then doubles it. Averaging over tapes and orientations selects one fixed axis attaining the stated bound. Nonnegativity of the gap gives the expected-gap claim.

## How much can a safe method save when it does move?

Under the requested **per-run** safety, the worst expected gap of any private fixed design is in fact greater than $(1-.0000073)D$. The absolute saving is below $1.88\cdot10^{-7}$. The movement bound above remains useful for methods protected only in expectation at stationary starts. The refinement uses a different fixed error field and requires protection at nonstationary starts too.

For $0\le\lambda\le1/4$, keep the same shift $D(A-B)$ in physical units, but replace the unshifted alternative in normalized units by
$$
 F_\lambda(x)=q(x)-\lambda t+H(r-b_\lambda t),
 \qquad b_\lambda=b-\lambda/C>0.
$$
Use the previous global extension with $\alpha=-b_\lambda$ and the original $J=H^*$. Its strong convexity persists since $b_\lambda\le b$. Its scalar formula holds through $|t|\le.61r$, since for $\rho>3r$ the derivative is at most $b_\lambda |t|-b^2\rho/3<0$ there. The extension for $G$ also holds throughout this larger cone, by the same derivative check. The extension of the $H$ term is nonnegative and vanishes at $\lambda e$ by taking the supremum there. Therefore the minimizer is $\lambda e$ in normalized units, well inside the physical ball.

For $z=r+kt$ let $P_z(u)=H(z-u/C)+u$. The unshifted difference now equals
$$
 F_\lambda(x)-f(x)=P_z((1-\lambda)t)-G(z).
$$
A sufficient condition for the two shifted physical values to be within $2\delta$ is
$$
 |t|\le l_\lambda r,\qquad
 l_\lambda=\frac{l}{1-(1-kl)\lambda}.
$$
Indeed $l_\lambda\le.609$, and the condition puts $(1-\lambda)t$ in $[-wz,yz]$. The negative endpoint gives the stated threshold, with the positive endpoint less restrictive.

At a given site the applicable $\lambda$ form a closed interval ending at $1/4$, or the empty set. A single report can cover the scored value and every applicable alternative. To see this, compare the extreme applicable parameters. Their arguments to $P_z$ differ by at most $wz/4$ since the larger absolute argument is at most $wz$ and the smaller is at least three quarters of the larger. Throughout the interval
$$
 0\le P_z'(u)\le [1-2m(1-y/C)z/C]_+ .
$$
Thus the range of the alternatives is at most $wC/[32m(1-y/C)]$ in normalized units, less than $2\delta$ in physical units. Each alternative is itself within $2\delta$ of the scored function. Report the midpoint of the minimum and maximum among the applicable physical values and the scored value, using zero at zero. This is one fixed field independent of the private tape. Each alternative can clip that field to its allowed intervals elsewhere.

If the fixed sites all satisfy the condition at $\lambda$, per-run safety on that alternative forces $\|X\|^2/2\le\lambda e^\top X$ in normalized coordinates. Hence $\|X\|\le2\lambda$. Strong convexity of the scored objective bounds the fractional decrease $Z$ by $4\lambda$. With probability taken jointly over a uniform axis and the private tape, the same cap union bound gives
$$
 \Pr(Z>4\lambda)\le
 128\,\frac{4^{63}(63!)^2}{\pi (126)!}\frac{1}{127l_\lambda(1+l_\lambda^2)^{63}} .
$$
Since $0\le Z\le1$, integrate over $4\lambda\in[0,1]$ and average over axes. The checker takes a decreasing upper staircase with 1,000 steps, giving $\mathbb E Z<.0000073$ for some fixed orientation.
