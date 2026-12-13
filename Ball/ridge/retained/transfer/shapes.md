# Blind transfer objectives

For orthonormal hidden directions \(e,w\), set \(p=(t,z)=(e^\top x,w^\top x)\) and
\(f(x)=\|x\|^2/2+g(t,z)\). Each pair differs only in the linear term
\(-bt\). In every case \(f(0)=0\), \(\nabla f(0)=-be\), and the Hessian is
the identity on the orthogonal complement. All plane Hessian bounds below
include the baseline identity. Strong convexity makes each stationary point the
unique global minimizer. Its orthogonal complement component vanishes.

| Family | Main b | Main norm | Near b | Near norm |
|---|---:|---:|---:|---:|
| tilted | 1.54 | 0.854778 | 0.0077 | 0.004274 |
| elliptic | 1.615659 | 0.957939 | 0.009306 | 0.004035 |
| oblique | 1.51 | 0.774805 | 0.0062 | 0.004000 |

The table is rounded. The module uses closed forms for all six points.

## Tilted quadratic

The plane Hessian \(H\) has equal diagonal entries 2.6 and off-diagonal
entries 1.25. Its eigenvalues are 1.35 and 3.85. The minimizer is
\(H^{-1}(b,0)^\top\).

## Elliptic square root

Let \(B=\left(\begin{smallmatrix}4&-2\\-2&5\end{smallmatrix}\right)\),
\(q=p^\top Bp\), and \(g=0.4(\sqrt{1+q}-1)-bt\).
With \(h=0.4/\sqrt{1+q}\), the excess Hessian is
\(h[B-(Bp)(Bp)^\top/(1+q)]\).
Cauchy–Schwarz in the positive definite \(B\) inner product bounds it
between zero and \(0.4B\). The full upper eigenvalue is at most
\(1+0.4(9+\sqrt{17})/2<3.625\).
The stationarity equation \((I+hB)p=(b,0)^\top\) gives
\(z/t=2h/(1+5h)\). Prescribing \(h=0.2\) for main or \(0.39999\) for near
fixes \(q=(0.4/h)^2-1\), hence the positive \(t\) and the required \(b\).

## Oblique curvature ramp

Rotate to \(s=0.8t+0.6z\), \(r=0.6t-0.8z\). The plane objective is
\(1.55\|p\|^2/2+2.35\phi(s)-bt\), where \(\phi\) and its derivative vanish
up through \(a=0.22\). The continuous second derivative rises linearly from
zero to one over \([a,a+L]\), \(L=0.22\), then stays one. Thus the objective
is twice continuously differentiable with plane eigenvalues 1.55 and
\(1.55+2.35\phi''(s)\le3.90\). The code integrates the ramp exactly.
At stationarity \(r=0.6b/1.55\). The near point has \(s=0.8b/1.55=0.0032<a\).
For the main point \(\phi'(s)=s-a-L/2\) gives
\(s=(0.8b+2.35(a+L/2))/3.9\approx0.509>a+L\), verifying the active branch.
