# Calibrating a projected step with one paid value

The [algorithm](calibrate.py) uses $k-1$ pilot readings and one adaptive value. It returns a point on the pilot ray without paying for a second directional finite difference. With exact projected gradient data, this finds the best point on the ray for every quadratic. A sharp safety calculation also gives nonincrease on every 1-strongly convex, 4-smooth function in the bounded-error game.

## Why this radius

For a unit vector $v$ with $g=-\nabla f(0)^\top v>0$, let $F(t)=f(tv)-f(0)$. In the ideal case observe $F(r)$ at $r=\min(1,g/2)$ and set
$$
 K=\frac{2(F(r)+gr)}{r^2},\qquad s=\min(1,g/K).
$$
For a quadratic, $K$ is precisely the Rayleigh quotient along $v$. Even on an arbitrary smooth member of this class, $F(s)\le-3gs/32$. The [curvature argument](condition.md) proves the bound by determining where the extreme second derivatives must occur. It also shows that if one insists on exact quadratic minimization and nonincrease for all such functions, a single exact trial value suffices up to a sharp curvature ratio between 9 and 10. This only uses exact slope and trial information. For estimated slopes use the certificate below.

The scalar fit is the familiar quadratic interpolation step. The questions here concern its sharp safety range and the cost of using a single function evaluation for this fit in a small zeroth-order budget. This is different from an [exact line search on the entire smooth class](https://doi.org/10.1007/s11590-016-1087-4). We do not assume an oracle that optimizes along a chosen direction.

## What the earlier values actually give

Use $m=k-1$ Haar axes $V$ and sites given by the columns of $hVT$ with $T=aI+(b-a)\mathbf1\mathbf1^\top/m$. For exact values use $h=10^{-6}$ and $a=b=1$. For the noisy tests use $h=.1$, $p=\max(.1,1/m)$, $a^2=m(1-p)/(m-1)$, $b^2=mp$. Each direction is unit. For paid vector $y$ and free report zero let
$$
 Z=T^{-1}(1.25h^2\mathbf1-y)/h,\quad G=\|Z\|,\quad v=VZ/G,\quad w=T^{-1}Z/G.
$$
For zero norm use any pilot direction and output zero after padding. The initial negative slope satisfies $|g-G|\le E$ with
$$
 E=(.75h+\delta/h)\|w\|_1+\delta|\mathbf1^\top w|/h .
$$
This follows by Taylor bounds in each measured direction. The last term uses the same unknown starting value for the entire pilot. Let $r=\min(1,G/2)$ and read $y_r$. Propose $s=\min(1,G/\widehat K)$ using $\widehat K$ clipped to $[1,4]$ in the preceding fit with $y_r,G$ substituted for $F(r),g$.

## An exact safe interval from the scalar data

The available intervals imply
$$
 L=y_r-2\delta\le F(r)\le U=y_r+2\delta,\qquad
 A=\max(-4,G-E,r/2-U/r)\le g\le B=\min(4,G+E,2r-L/r).
$$
For fixed $g$ the greatest possible value at $r$ is $u(g)=\min(U,-gr+2r^2)$. For $0\le t\le r$ the largest possible $F(t)$ occurs at $g=A$ with curvature 4 first and then 1. Put
$$
 b_0=r-\sqrt{(2r^2-Ar-u(A))/1.5}.
$$
Then the upper envelope on this interval is
$$ -At+2t^2-1.5(t-b_0)_+^2. $$
For $t\ge r$ put $g_*=\operatorname{clip}_{[A,B]}(2r-U/r)$, $u_*=u(g_*)$. The sharp upper envelope is
$$
 u_*+\left[-g_*+r+\sqrt{6(u_*+g_*r-r^2/2)}\right](t-r)+2(t-r)^2.
$$
Here the extremizer has curvature 1 first, then 4.

For fixed slope these formulas follow from arranging the extra curvature to maximize the ratio of the target and measured integration kernels as in [the one-reading theorem](condition.md). For the early envelope, where the value constraint is active, the derivative with respect to $g$ is $-t+(t-b_0)_+ r/(r-b_0)\le0$ with the switching point recomputed at that slope. When inactive it is $-t$. For the late envelope with active constraint the slope at $r$ has derivative $-1+3r/\sqrt{6(U+gr-r^2/2)}\ge0$. When inactive the whole value decreases with $g$. Thus the stated choices maximize the envelopes, including their endpoint limits.

The largest nonnegative safe distance up to one is the last zero or the ball cap. The [implementation](calibrate.py) solves these quadratic equations directly. If the proposal exceeds the safe endpoint, it takes 99% of the endpoint. Strong convexity then supplies a margin. Otherwise it accepts the proposal. This is safe for every feasible sequence of bounded errors, irrespective of how the errors respond to sites. The exactness claim concerns only these two intervals. Additional joint restrictions from the actual pilot may permit a longer move. The code uses floating point with no formal rounding guarantee.

## Usage

From this directory run the following with NumPy, using the given report zero at zero.

    from calibrate import solve
    result = solve(read, d=128, c=.02)
    x = result.x

The callback receives 64 sites for this example. A fixed seed is available for replay. Keep actual private draws from the oracle until each query is made. See the [independent checks](line_audit.md), [frozen test design](protocol.md) and [evaluation](README.md).
