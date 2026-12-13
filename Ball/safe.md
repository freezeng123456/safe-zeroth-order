# A one-call safeguard for any proposed move

[Source](probe.py) · [Model](README.md) · [Prospective transfer test](validation/README.md)

Assume the given report is zero at the origin and every error has magnitude at most $\delta$. Use at most $k-1$ additional calls to produce any point z inside the unit ball. If it is zero, stop. Otherwise make the last purchase at z, receive y and set
$$
 D=\|z\|^2/2,\qquad U=y+2\delta,\qquad
 t=\operatorname{clip}_{[0,1]}(1-U/D),\qquad X=tz .
$$
This rule uses the curvature lower bound 1. In general replace D by $m\|z\|^2/2$ and subtract the initial reading from y. It does not need independent errors, random probe geometry or a specific base method.

For every compatible clean function, on **every run**,
$$
 f(X)\le f(0),\qquad
 f(X)\le f(z)+(4\delta-D)_+. \tag{1}
$$
Thus if $D\ge4\delta$, one final evaluation suffices to dominate both candidate values. This remains possible when the two error intervals overlap. The final decision can be an unmeasured interior point of the segment.

Indeed, with $\Delta=f(z)-f(0)\in[U-4\delta,U]$, strong convexity gives
$$
 f(tz)-f(0)\le t[\Delta-(1-t)D],\qquad
 f(tz)-f(z)\le(1-t)[-\Delta-tD].
$$
When $0<t<1$, use $U=(1-t)D$ to get the first upper bound zero and the second at most $(1-t)(4\delta-D)$. For $t=0$, $U\ge D$ suffices. For $t=1$, $U\le0$ suffices.

If a base algorithm at $k-1$ calls guarantees mean gap at most B, the protected rule at k guarantees at most $\min(2,B+4c/\sqrt d)$. This preserves the limiting upper bounds in [the projection analysis](bounds.md) for fixed c. The unprotected method gets one more exploratory direction at equal cost. It may be preferable in expectation.

## Why the extra term is unavoidable for this local comparison

Suppose the only inputs to the safeguard are z, the old and new reports, m and $\delta$. At $U=D$, consider $f_+(x)=\|x\|^2/2-\delta$ and $f_-(x)=\|x\|^2/2-4\delta\langle x,z\rangle/\|z\|^2+\delta$. Both allow the same reports 0 and $D-2\delta$. When $4\delta\le\|z\|\le1$ both minimizers are inside the unit ball. The first function forces any uniformly safe method to output zero. For the second this incurs excess $4\delta-D$ compared with z. Hence (1) is sharp when this number is positive and the displayed norm conditions hold. Extra information in earlier probes could permit a tighter rule.
