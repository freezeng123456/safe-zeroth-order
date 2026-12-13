# Two checks along a proposed direction

Use $k-2$ queries for the fixed centered proposal with step .30. Call its clipped result $rv$ with $\|v\|=1$, $0\le r\le1$. A zero proposal takes any unit direction. The new information is a pair of scalar readings after the direction is chosen. [Implementation](methods.py).

With $\delta=c/\sqrt d$, take $h=\min(.5,\sqrt{8\delta/3})$ when positive and $1/d$ otherwise. Put $a=-h$ for $r\ge h$ and $a=h$ otherwise. Read $y_0$ at $rv$, then $y_1$ at $(r+a)v$. All sites lie in the ball. For $G(t)=f(tv)$ use

$$
 s=\frac{y_1-y_0}{a}-1.25a,\qquad E=\frac{2\delta}{h}+.75h,\qquad
 b={\rm sign}(s)(|s|-E)_+ .
$$

If $y_0+2\delta\le0$ return $v\,{\rm clip}_{[0,1]}(r-.4b)$. Otherwise apply the [one-call safeguard](../safe.md) to the proposal and its reading $y_0$. The second reading is always charged.

## Pathwise guarantee

The corrected difference has $|s-G'(r)|\le E$ because $G''\in[1,4]$ almost everywhere. The secant subtracts the midpoint curvature term $2.5a/2$ and incurs at most $1.5|a|/2$ bias. The positive radius minimizes E subject to $h\le.5$. Thus b has the correct sign whenever nonzero and $|b|\le |G'(r)|$. Write l for the absolute change in radius on the first branch. Smoothness gives
$$
 G(r_{\rm new})\le G(r)-|b|l+2l^2\le G(r)-.2|b|l.
$$
The first check certifies $G(r)\le G(0)$. Combining both branches, the final result never worsens the origin and loses at most $(4\delta-r^2/2)_+$ relative to the proposal. This holds with reactive errors and arbitrary previous queries. A gain over a proposal with two more independent directions requires a separate comparison.

## Why the check could pay

With exact readings and vanishing h, .4 minimizes the worst absolute residual factor over scalar curvatures in $[1,4]$. In the ideal quadratic calculation let $P$ have rank $k-3$, $L=\|P\nabla f(0)\|$ and $K=v^\top H v$. With the radius and update both interior, $r=.3L$. The first branch then gains exactly
$$
 .4(1-.2K)L^2(1-.3K)^2
$$
over that truncated fixed rule. This vanishes at $K=10/3$, so the extra calls cannot be expected to pay near that curvature. It is large when an initially understepping direction has low curvature. For positive h and errors, the interval can suppress small corrections entirely. The two missing directions cost order $1/d$ on regular families. The [forecast](forecast.md) includes their actual ranks and clips.

This contrasts two uses of the same finite budget. Rec probes a new subspace after changing the center. Ray spends its last two calls on a scalar decision along an already chosen direction. A strong static step is needed as a control for either claim.
