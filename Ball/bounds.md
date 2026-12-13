# From quadratic recovery to a smooth objective

[Problem and results](README.md) · [Runnable algorithms](probe.py) · [Adaptive lower bounds](skeptic.md) · [Where the transfer fails](hidden.md) · [Large errors](tails.md)

Write $k=\lfloor d/2\rfloor$, $p=k/d$, $g=\nabla f(0)$, $T=\|g\|$, $u=\arg\min f$, $F=f(0)-f(u)$ and $\delta=c/\sqrt d$. The initial reading is 0, which need not be the clean value.

## Deterministic and adaptive benchmarks

Returning zero guarantees 2 by smoothness and stationarity. Against a deterministic adaptive rule, answer every query x by $2\|x\|^2$. A unit vector u perpendicular to the span of the at most k queries exists. Both functions $2\|x\|^2\pm4u^\top x$ realize the entire transcript exactly. At any output their average gap is at least 2. This determines the path first and then selects a consistent function, which is valid for a known deterministic algorithm. For private designs, take u uniform on the sphere independently of the seed. Even exact projections on adaptive directions leave expected squared error at least $1-p$ by [orthogonal conditioning](skeptic.md). This gives the universal lower bound $2(1-p)$.

## A single projection inequality

For an orthogonal projector P and an estimate v in its range, return the Euclidean projection of $-v/4$ onto the unit ball. Since $T\le4$, the true point $-Pg/4$ is already in that ball. The output z stays in the range of P. Smoothness and nonexpansiveness of projection give the pathwise inequality
$$
 f(z)-f(u)\le F-\frac{\|Pg\|^2}{8}+2\|z+Pg/4\|^2
 \le F-\frac{\|Pg\|^2}{8}+\frac{\|v-Pg\|^2}{8}. \tag{1}
$$
A rotationally invariant P of rank n has $\mathbb E\|Pg\|^2=(n/d)T^2$. No independence between estimation error and P is used.

For a quadratic with Hessian $I\preceq H\preceq4I$, $F=u^\top H u/2$ and $g=-Hu$. If $s=n/d\le1/2$, then
$$
 F-sT^2/8\le 2(1-s).
$$
Indeed $\lambda/2-s\lambda^2/8$ increases on $[1,4]$. At c equal to zero, k orthonormal directions at radius h give projection errors at most $2h$ per coordinate from forward differences. Sending h to zero proves that the **infimum** over methods equals $2(1-p)$ for unknown anisotropic quadratics, including adaptive methods. On the shifted isotropic family subtract the known quadratic term and take h equal to one to attain the bound exactly.

For the full class use the convex 3-smooth function $f(x)-\|x\|^2/2$. Subtract its tangent at zero, then take a gradient step of length $1/3$ from u. Nonnegativity yields
$$
 F\le -g^\top u-\|u\|^2/2-\|g+u\|^2/6.
$$
Maximizing over $\|u\|\le1$ gives $F\le T^2/2$ for $T\le1$ and $F\le 2-(4-T)^2/6$ for $1\le T\le4$. Use the piecewise bound throughout. Completing the square on the second piece gives
$$
 F-sT^2/8\le 2-\frac{8s}{4+3s}. \tag{2}
$$
Thus the achievable noiseless high-dimensional upper limit at half the dimension is $14/11$. The [hidden-component lower bound](hidden.md) is strictly larger than the quadratic answer 1.

## Center the readings to cancel a common unknown offset

For $k\ge2$, let Q have k Haar orthonormal columns and $C=I-\mathbf1\mathbf1^\top/k$. Read Y at $hQ_i$, $0<h\le1$. Use $P=QCQ^\top$ and $v=QCY/h$. This sacrifices one direction, leaving $n=k-1$ and $s=n/d$. The centered method uses a rank n projection of the same random frame, with no fitted intercept. Set
$$
 D_{\rm smooth}=\tfrac32\sqrt{k/(d-1)},\qquad
 D_{\rm quad}=\sqrt{9k/[8(d+2)]}.
$$
For the relevant D,
$$
 \left(\mathbb E\|v-Pg\|^2\right)^{1/2}\le Dh+\sqrt{k/d}\,c/h . \tag{3}
$$
Consequently add $(Dh+\sqrt{k/d}\,c/h)^2/8$ to the respective clean upper bound using s. Minimize at $h=\min(1,\sqrt{\sqrt{k/d}\,c/D})$ for positive c. Always compare with 2.

To prove (3), write the clean directional remainder as
$$
 r(q)=\frac{f(hq)-f(0)}h-g^\top q-\frac54h\|q\|^2 .
$$
The gradient of $f(x)-5\|x\|^2/4$ is $3/2$-Lipschitz by the spectral curvature interval, so r on the unit sphere is $3h/2$-Lipschitz. The spherical Poincaré inequality gives variance at most $9h^2/[4(d-1)]$. Equivalently, expand in spherical harmonics, where the first positive eigenvalue of the negative spherical Laplacian is $d-1$. For a quadratic, the fourth moments of a uniform direction give variance $h^2\operatorname{Var}(\lambda)/[2(d+2)]$ where the eigenvalues have equal weights. Their variance is at most $9/4$. Subtracting the true scalar mean from all k remainders before applying C does not affect v. The contraction of C bounds the squared norm by the sum of the k centered squares. The error vector has norm at most $\sqrt k\,\delta$. Apply the triangle inequality in mean square.

A second option for any k uses the forward estimates $(Y_i-Y_0)/h-5h/4$ and all k directions. The coordinate bias is at most $3h/4$ by directional curvature and the noise contribution is at most $2\delta/h$. In (1) use $s=p$ and add $k(3h/4+2\delta/h)^2/8$. This is especially useful at small c for fixed d.

## Scope of the transfer

As $d\to\infty$ with $c>0$ fixed, the centered guarantee for the full class is at most
$$
 \frac{14}{11}+\begin{cases}
 3c/8,&c\le 3/2,\\
 (3/2+c)^2/16,&c>3/2 .
 \end{cases}
$$
It beats 2 up to $c<\sqrt{128/11}-3/2$. A different [threshold method](tails.md) covers every fixed c in sufficiently high dimension. These comparisons are for the worst **expected** clean gap. An individual run of a private design can be worse than returning zero.
