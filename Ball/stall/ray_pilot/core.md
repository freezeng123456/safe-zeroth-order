# Hiding the even information at short radii

Use the dimensionless coordinates of [the smooth construction](shell.md). Put $z=.8u+.6w$, $h=-.6u+.8w$ for an orthonormal pair $(u,w)$. For a unit measurement direction $v$, write
$$
 Z_v=z^\top v,\quad t=\frac{h^\top v}{\sqrt{1-Z_v^2}},\quad
 \zeta=\frac{Z_v}{\sqrt{1-Z_v^2}} .
$$
At a nonzero site $x$ on this oriented ray set $r=\|P_{z^\perp}x\|$, $\beta=w^\top x$, $q=\|P_{\{z,h\}^\perp}x\|$. Thus $\beta=r(.6\zeta+.8t)$ and $q=r\sqrt{1-t^2}$.

Call an axis good if $(|Z_v|,|t|)$ lies in the union of these five closed rectangles with lower left corner zero.

| $Z$ | $T$ |
|---:|---:|
| .12 | .376 |
| .19 | .366 |
| .25 | .35 |
| .34 | .325 |
| .42 | .30 |

For the known $Z_v$ choose the first row with $|Z_v|\le Z$. The value of $T$ depends only on that known scalar. Either orientation of a good axis qualifies.

On this set at $0<r\le .75$ the clean function is $\|x\|^2/2-1.25 z^\top x + J(t)$, where
$$
 J(t)=.75 q-\frac{.75^2}{3}+.75(.5-q+\beta)_+^2 .
$$
The first two terms of the clean function are determined by the radius and $Z_v$. We show that $J(t)$ has width below $.068$ throughout $[-T,T]$, so the entire report can depend on the same known data. The allowed **normalized** error is $\delta/(2D)>.034$. Use $J(-T)+.034$ in place of $J(t)$ for the report. At the origin use zero. This construction works individually for both signs of a pair and requires no knowledge of the other queries.

## Width calculation

Set $H_t=\sqrt{1-t^2}$, $L_t=H_t-.8t-.6\zeta$. The [directed checks](core_check.py) ensure $L_t>0$ on this interval. The minimum of $J$ occurs at $-T$. Indeed $J(t)\ge J(-t)$ for $t\ge0$. For $t\le0$ the first term is nondecreasing, and $L_t$ is decreasing since $T/H_T<.8$. Hence it suffices to upper bound $J(t)-J(-T)$ for $0\le t\le T$.

For $r\le .5/L_{-T}$ both squared terms are active. Expanding the difference gives
$$
 .75[.8r(T+t)-r^2(L_{-T}^2-L_t^2)] .
$$
Its maximum over real $r$ is $.12(T+t)^2/(L_{-T}^2-L_t^2)$. We have
$$
 L_{-T}-L_t=(T+t)\left(.8-\frac{T-t}{H_t+H_T}\right),\qquad
 L_{-T}+L_t\ge 2(H_T-.6\zeta).
$$
Since $T/H_T<.8$, one has $(T+t)/(.8-(T-t)/(2H_T))\le 2T/.8$. The width here is at most $.15T/(H_T-.6\zeta)$.

After $r=.5/L_{-T}$ the subtracted positive-part square vanishes. The difference is then convex in $r$, since only a linear term and one squared positive part remain. If that interval reaches $.75$, check its two endpoints. The first was covered above. The second is bounded by
$$
 \tfrac9{16}(1-H_T)+.75\left(.5-.75(H_T-.8T-.6\zeta)\right)_+^2 .
$$
Both bounds are nondecreasing in $\zeta$, so evaluate them at $Z/\sqrt{1-Z^2}$. On all five rows the first is below .06741 and the second below .04831. [Rational log](core_check.log).
