# At 128 dimensions the second lost direction costs too much

On the [continuous profile family](../continuum.md), allow 64 paid calls. Let risk be the worst expected clean gap, with the objective fixed before private randomization and errors allowed to react to queries. The bounds below use rational arithmetic (archived path `obstruction.py`) (log (archived path `obstruction.log`)).

| Noise coefficient $c$ | A feasible fixed batch | Every adaptive policy of query rank at most 62 |
|---|---:|---:|
| 0 | $<.256$ | $>.26005$ |
| .02 | $<.2572$ | $>.26005$ |

**Scope.** Rank means the dimension of the span of **all paid query sites** on a run. The output can be any point in the unit ball. This covers 62 independent pilots followed by two readings along their span. It does not cover a policy that queries in more directions but uses only 62 of them in the output. Even two responsive calls can retain rank 63 or 64. This is a family-specific result.

## Give the adaptive learner exact coordinates

Use profile B alone, offset and errors zero, and a uniform hidden unit vector $e$. Write $h=3/2$, $B=.541$, $C=h+3B$. Grant the learner the exact inner product of $e$ with each new orthogonalized query direction. This simulates the original observations, including all linearly dependent queries. Condition on the private tape. After each new coordinate the unobserved residual is uniform on the remaining sphere of its known radius, since the next direction is chosen from past information. After all sites, pad to 62 coordinates by the same rule. Thus the squared length $p$ of the granted projection has the fixed-frame law $\mathrm{Beta}(31,33)$, even with data-dependent ranks.

Conditional Jensen in $e^\top x$ replaces $e$ by its granted projection in the objective lower bound. Dropping any perpendicular output component then decreases the norm cost. Minimize over unrestricted signed length along the projection. The full-square extension of B gives projected gap $C^2(1-p)/[8(1+3p)]$. For $hp<B$ the true optimizer instead has length $h\sqrt p$. Completing the square gives the exact relaxed gap
$$
 G(p)=\frac{C^2(1-p)}{8(1+3p)}
       -\frac{3(B-hp)_+^2}{2(1+3p)}.
$$
For the first term retain the first 16 terms of
$\tfrac{C^2}{32}(1-p)\sum_{j\ge0}[3(1-p)/4]^j$.
For the subtraction replace $1+3p$ by one. The moments use
$\mathbb E[p^j\mathbf1_{p<t}]=\frac{(31)_j}{(64)_j}I_t(31+j,33)$
with rising factorials and the beta CDF. The first term exceeds .2601208 and the subtraction costs less than .000062. The average over $e$ lower-bounds worst risk.

## A batch needs only the estimated direction

Draw 64 Haar orthonormal axes $v_j$, query $\rho v_j$ at $\rho=.9$ and return $s u$ with $s=.8$ and
$$
 z=\sum_j v_j (\rho^2/2-y_j)/(h\rho),\qquad u=z/\|z\|.
$$
Use the first axis if $z=0$. Write $P$ for their projection, $m=\|Pe\|$, $l=e^\top u$, $A=.233$ and $E=A+1/6$. Here $m^2\sim\mathrm{Beta}(32,32)$,
$\mu=\mathbb E m=4^{32}\binom{64}{32}/[2\binom{128}{64}]$
and $r=\Pr(m<1/2)<.00000958$.

First take the ideal direction $Pe/m$. At fixed length $s$ and scalar projection $t=sm$, the A gap is bounded by $(1+s^2)/2-t+1.5(E-t)_+^2$ and B by its full-square extension. Since $s/2\ge E$, the ideal mean bounds are
$$
 U_A=(1+s^2)/2-s\mu+1.5E^2r,\qquad
 U_B=C^2/8+5s^2/4-Cs\mu.
$$
At any point the gap of an interpolated objective is at most the corresponding mixture of endpoint gaps.

For the actual direction, $\|z-Pe\|\le D+W$ where $D=1.05c$ covers both offset and paid errors since $2c\sqrt{64/128}/(h\rho)\le D$. Both hinges are bounded by $h(t-A)_+^2$. Thus one can use
$W^2=\rho^2\sum_j(e^\top v_j-A/\rho)_+^4$.
For $\tau=A/\rho$ the spherical coordinate density above $\tau$ is at most $M\exp[-L(x-\tau)]$ by log concavity, with
$$
 M=\frac{4^{63}(1-\tau^2)^{62}}{3\binom{126}{63}},\qquad L=125\tau/(1-\tau^2).
$$
This uses $\pi>3$. Integration gives $\mathbb E W^2\le64\rho^2\,24M/L^5<.00126^2$.

For $m\ge1/2$, each clean pilot coefficient without offset has the true sign and at least two thirds its magnitude since each hinge is at most $t_+/2$ on the pilot range. Hence $e^\top z\ge 2m^2/3-mD>0$ and
$$
 m-l=\frac{m^2-l^2}{m+l}\le 2\|Pe-z\|^2.
$$
For smaller $m$, use $m-l\le2m\le1$. Both endpoint objectives at fixed length are $h$-Lipschitz in scalar projection on the ball. The uniform upper bound is therefore
$$
 \max(U_A,U_B)+hs\,[2(D+.00126)^2+r].
$$
This argument charges the directional effect of errors even if the profile and errors change the estimated norm. It never assumes independent report errors.
