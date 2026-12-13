# Independent held-out functions

The five profiles in `withheld.py` were fixed without reading prior results, protocols, or code. They use a deterministic orthonormal frame supplied by the caller, fixed before probes are drawn. No parameter depends on the probe realization. Use the order from `suite()`. The first four profiles have a unit minimizer. The final profile is a separate near-origin stress test.

Write \(P=I-SS^T\), \(z=w-u\), \(p=R-w^Tw=\|Px\|^2\), and \(h=x-Su\). Then \(\|h\|^2=p+z^Tz\). Each formula has value zero and zero gradient at \(h=0\). The Hessian bounds below guarantee that this is the unique global minimum. The methods return the objective gap. A caller wanting the clean initial reading zero can subtract the value at the origin from all clean readings. The method `pull` is \(-\partial_w F(R,w)\) at **fixed** \(R\), so \(\nabla_x F=2F_R x-S\,\mathrm{pull}\).

## Spire and Shelf

Both use \(F=(ap+z^TBz)/2\), so the Hessian is \(aP+SBS^T\). Spire has \(a=1\) and diagonal entries \((1,2.25,4)\). Shelf has \(a=4\) and diagonal entries \((1,1.125,2.8,3.7)\). The targets emphasize the stiffest coordinate for Spire and the softest for Shelf.

## Ellipsoid

Set \(M=0.18P+S\operatorname{diag}(1,0.3)S^T\), \(D=h^TMh\), \(\sigma=0.35\), \(t=\sqrt{1+D/\sigma^2}\). The objective is
\[
 F=\tfrac12\|h\|^2+3\sigma^2(t-1).
\]
The extra Hessian is \(3[M/t-(Mh)(Mh)^T/(\sigma^2 t^3)]\). Cauchy–Schwarz gives \((Mh)(Mh)^T\preceq DM\), bounding the extra Hessian between \(3M/t^3\) and \(3M/t\preceq3I\). The perpendicular and projected directions share a changing curvature scale.

## Slant and SlantNear

For the matrix \(H\) in the source, \(HH^T=I_3\). Let \(H_i\) denote its four columns, \(b_i\) the offsets, \(s_i\) the widths, \(v_i=H_i^Tz/s_i\), and \(g=\log\cosh\). These profiles use
\[
 F=\tfrac12(3.75p+z^Tz)+3\sum_i s_i^2[g(b_i+v_i)-g(b_i)-v_i g'(b_i)].
\]
The projected Hessian is \(I_3+3H\operatorname{diag}(\operatorname{sech}^2(b_i+v_i))H^T\), bounded between \(I_3\) and \(4I_3\). Perpendicular curvature is 3.75 and cross derivatives vanish in this orthogonal decomposition. The offset ridges introduce asymmetry about the minimum. SlantNear changes only the minimizer radius, to 0.02.
