# A lower bound for every outer pilot

At \(d=128\), \(D=.02592\) and \(\epsilon=.02/\sqrt{128}\), every private-randomized adaptive pilot making at most 62 nonzero queries with \(\|x\|\ge .318\) has a fixed admissible objective and a deterministic bounded-error rule for which
\[
 \Pr\left(\cos\left(v,\tfrac{581}{881}(-\nabla f(0))
                 +\tfrac{300}{881}x_*\right)\ge .60\right)
 < .00042830.
\]
Here \(v\) is any decoder's single chosen direction. Repeated origin queries are harmless. The initial reading is exact. This disproves the .00043 sufficient target for these pilots. It leaves smaller radii and other ways to certify progress open. The same construction scales to any smaller positive true gap by rescaling space by \(\sqrt{D'/D}\) and values by \(D'/D\).

See [mixed.md](mixed.md) for extensions allowing up to 21 independent interior queries.

For probes of radius at least .647922 there is also an **exact** common exterior, which gives the upper bound \(2.901\cdot10^{-14}\) without any errors or limit on the number of probes.

## Interpolation used in both witnesses

Write \(f(x)=\|x\|^2/2+g(x)\) with \(g\) convex and 3-smooth. Prescribe triples \((x_i,g_i,p_i)\) for value and gradient. The necessary and sufficient conditions are
\[
 g_i\ge g_j+p_j\cdot(x_i-x_j)+\|p_i-p_j\|^2/6. \tag{1}
\]
For necessity, subtract the affine support at \(j\) from \(g\) and take a descent step of length one third times the gradient at \(i\). The resulting function is nonnegative. For sufficiency set
\[
 G(p)=\sup_j\{p\cdot x_j-g_j+\|p-p_j\|^2/6\},\qquad
 g(x)=\sup_p\{p\cdot x-G(p)\}.
\]
By (1), \(G(p_i)=p_i\cdot x_i-g_i\) and \(x_i\in\partial G(p_i)\). The proper closed \(1/3\)-strongly convex \(G\) has a unique maximizer of \(p\cdot x-G(p)\) for each \(x\). Strong monotonicity of its subgradient makes that maximizer 3-Lipschitz in \(x\), hence it is \(\nabla g(x)\). This proves interpolation even for an infinite set of prescribed triples.

Fix a unit axis \(u\), write \(z=x\cdot u,r=\|x\|\), and choose
\[
 k\in[1,4],\quad a=\sqrt{6D/(8k-4-k^2)},\qquad b=ka.
\]
Prescribe \((0,0,-bu)\) and \((au,-D-a^2/2,-au)\). Their two constraints reduce to
\(3a^2+(b-a)^2\le 6D\le 8ab-4a^2-b^2\), satisfied with the right equality. Hence \(f(0)=0\), \(x_*=au\), \(f(x_*)=-D\), and the target points along \(u\).

On a set \(K\), prescribe the value and gradient of \(g\) from \(q(x)=C+tr^2/2\), with \(0<t<3\) and \(m=3-t\). These data are mutually compatible. The four conditions against the two inner points reduce to \(tmr^2\) being at least each of
\[
 A_0=b^2-6C-2mbz,\quad A_a=4a^2-6D-6C-2maz,\quad
 B_0=b^2+6C+2tbz,\quad B_a=4a^2+6D+6C+8taz. \tag{2}
\]

## Noisy construction

Use \(k=2.08, t=1.39, A=.345\) and set
\[
 L=b/t,\quad H=4a/m,\quad C=(b^2+tm(L^2-A^2))/6,\qquad
 B=\sqrt{H^2+(4a^2+6D+6C)/(tm)}.
\]
Take \(K=\{\|x+Lu\|\ge A,\ \|x-Hu\|\ge B\}\). These inequalities give the \(A_0,B_a\) constraints exactly. At the crossing \(z_c=(A^2-B^2-L^2+H^2)/(2(L+H))=.01393885\ldots\), both values exceed .1598 while \(A_a,B_0<.0049\). The slopes in (2) then show \(A_0\) dominates to the left and \(B_a\) to the right. Thus all of (2) holds.

Consider \(r\ge R=.318\), \(|z|\le h r\) with \(h=.385\). The perpendicular norm is at least \(R\sqrt{1-h^2}>.293\), larger than the balls' intersection radius \(\sqrt{A^2-(z_c+L)^2}<.267\). Since \(-L<z_c<H\), no point with this perpendicular norm can belong to both closed balls. A point in one ball projects radially from that ball's center to a boundary point \(w\in K\), since the projection increases the perpendicular norm. The maximum possible distances to the two respective boundaries satisfy
\[
 d_A=A-\sqrt{R^2+L^2-2RLh}<.04021,
 \qquad d_B=B-\sqrt{R^2+H^2-2RHh}<.05600.
\]
Here \(R>h\max(L,H)\) ensures both square roots increase for larger radii.

The signs of the deviations matter. At the left boundary equality in \(A_0\) forces the function along the inward segment of length \(tA/3\) to have curvature 3 for \(g\). Indeed the descent proof of (1) is tight from \(w\) to \(w-(tw+bu)/3\) after subtracting the support at zero. The endpoint saturates the smoothness upper bound, so the entire segment does too by convexity of \(3\|x\|^2/2-g(x)\). At the right boundary equality in \(B_a\) makes the descent step from \(au\) after subtracting the support at \(w\) land on that support at \((4au+tw)/3\). Convexity makes \(g\) affine from \(w\) to this point, a segment of length \(mB/3\). Both lengths exceed their respective \(d_A,d_B\). Thus at distance \(s\) inside the left or right ball, \(g-q\) is respectively \(ms^2/2\) or \(-ts^2/2\). On \(K\) the difference vanishes.

Consequently throughout the band, writing \(Q(x)=r^2/2+q(x)\),
\[
 \ell=-td_B^2/2\le f(x)-Q(x)\le md_A^2/2=j,\qquad
 (j-\ell)/2<.001740410<\epsilon .
\]
Return \(Y(x)=Q(x)+(j+\ell)/2\) in the band and exact values elsewhere. This is a deterministic rule for each fixed objective and needs no access to the private random seed.

## Why adaptive decoders also fail

For fixed private coins, follow the hypothetical common readings \(Y\) at every nonzero call. All at most 62 query directions and the decoder's final direction are then fixed independently of a uniform \(u\). True and hypothetical paths agree until a query leaves the band. For the one-sided cap probability \(p(v)=\Pr(u_1\ge v)\), a union bound gives \(124p(.385)+p(.60)\). Integrating the density after bounding \(1\le s/v\) for \(s\ge v\) gives
\[
 p(v)\le \frac{4^{63}}{\pi {126\choose63}}\,
 \frac{(1-v^2)^{63.5}}{127v}.
\]
The total is below .00042830. Averaging over coins and then choosing one axis proves the stated fixed-objective claim. This controls only the probability of pilot success. The expected gap after two validation calls remains open.

## Exact common exterior and its radius

For \(K=\{r\ge R\}\), the worst values of (2) are \(A_0(-r)\) and \(B_a(r)\) since \(b\ge a\), \(b\le4a\), \(6D\ge3a^2\) and \(b^2\le4a^2+6D\). Put \(S=tR,U=mR\). Feasibility at \(R\) requires
\[
 b^2+2Ub-SU\le6C\le SU-6D-4a^2-8Sa.
\]
The corresponding condition is \(2(S-b)(U-4a)\ge b^2+8ab+4a^2+6D\). With the inner equality above this right side is \(16ab\). Set
\[
 R=(b+4a+\sqrt{32ab})/3,\qquad S=b+(3R-b-4a)/2,\quad U=3R-S,
 \qquad t=S/R.
\]
Choose \(6C\) at the common endpoint. Since \(S>b,U>4a\), both constraints only loosen at larger radii. Taking \(k=2.25\) gives \(R<.6479213263\) rounded up, and a shared exact transcript for all axes. The cap bound now has no escape term.

For aligned inner gradients and a differentiable radial exterior this radius is nearly sharp. At the boundary any such exterior supplies one scalar \(t\) from its radial derivative, necessarily in \([0,3]\) by the tangential curvature bound. The same two constraints imply \(S>b\) and \(U>4a\), since two negative factors would have product at most \(4ab\), and the required right side exceeds \(8ab\). For each ratio \(k\), minimization over feasible \(a\) takes the smallest allowed value as above. The arithmetic-geometric mean inequality gives the stated formula for \(R\). The minimizing ratio solves \(8k-20+2\sqrt{2/k}(k^2-4)=0\), strictly increasing on \([1,4]\). No sharpness is claimed for the noisy threshold or for a pilot confined to one single sphere.

Run `python3 check.py` here for all numerical margins. The proof uses only the displayed inequalities. `search.py` is an exploratory parameter search, unnecessary for verification.
