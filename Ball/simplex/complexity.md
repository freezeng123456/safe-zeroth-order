# A complexity limit for exact gradient uncertainty

Cao, Wen and Yuan [ask in equation (56)](https://arxiv.org/pdf/2307.00358v3#page=34) for the largest Euclidean error of the gradient of a simplex interpolant. The [directional problem](transport.md) has a convex formulation. Here the outer maximization over directions is NP-hard, even at a sampled vertex, on rational simplices with strictly acute dihedral angles, and even if the objective class is restricted to quadratics. Unless P = NP, there is no fully polynomial-time approximation scheme for the norm. This does not preclude good constant-factor approximations.

Let $\mathcal R(E)$ denote the supremum of $\|\nabla\widehat f(0)-\nabla f(0)\|$ for functions with gradient Lipschitz constant 1, using the interpolation sites $0,E_1,\ldots,E_n$ where $E_i$ are the columns of an invertible matrix $E$. The computational input consists of rational coordinates in binary, with $n$ variable. We reduce from unweighted [Simple Max Cut](https://doi.org/10.1016/0304-3975(76)90059-1).

## Construction

Given an undirected simple graph with adjacency matrix $A$, $n\ge2$ vertices, $m$ edges and maximum cut size $M$, take
$$
 \epsilon=1/(1000 n^4),\quad R=\epsilon A+2n\epsilon^2\mathbf1\mathbf1^\top,\quad
 H=I-R,\quad E=H^{-1}.
$$
The inverse exists since $\|R\|_{\rm op}\le2n\epsilon$. The entries of $E$ are rationals computable in polynomial time with polynomial bit length, by clearing denominators and bounding determinants of the integer matrix and minors. The constant 1000 can be increased to put the simplex arbitrarily close to the coordinate one.

The gradients of the nonbase barycentric coordinates are the rows of $H$. Their Gram matrix is $H^2$, whose off-diagonal entries are strictly negative since
$$
 (R^2)_{ij}\le n\epsilon^2(1+2n\epsilon)^2<2n\epsilon^2,\qquad
 2R_{ij}\ge4n\epsilon^2.
$$
Its row sums are at least $1-4n\epsilon>0$. The gradient at the base is minus the sum of the others. Hence every dihedral angle is acute by the [geometric criterion](README.md). In particular each directional support at the base is already attained by some quadratic. The reduction below also follows directly from Taylor bounds.

## A narrow interval encodes the cut

For any admissible function, write $r_i=2(f(E_i)-f(0)-\nabla f(0)^\top E_i)$. Then $|r_i|\le(E^2)_{ii}$ and the gradient error equals $Hr/2$. The maximum of the squared norm on this box occurs at a corner. For $s\in\{-1,1\}^n$, define
$$
 z^+_i(s)=s_i(E^2)_{ii},\qquad
 z^-_i(s)=(E\operatorname{diag}(s)E)_{ii}.
$$
The second vector is realized by $f(x)=x^\top\operatorname{diag}(s)x/2$. Thus for the full class and the quadratic subclass alike,
$$
 \tfrac14\max_s\|Hz^-(s)\|^2\le\mathcal R(E)^2
 \le\tfrac14\max_s\|Hz^+(s)\|^2 .
$$

The Neumann series gives $\|E-I\|\le3n\epsilon$ and $\|E-I-R\|\le5n^2\epsilon^2$. Since $R_{ii}=2n\epsilon^2$, $|E_{ii}-1|\le7n^2\epsilon^2$. Expanding $E=I+(E-I)$ shows $\|z^\pm-s\|_\infty\le23n^2\epsilon^2$. Therefore
$$
 |\|Hz^\pm\|^2-\|Hs\|^2|
 \le (1+2n\epsilon)^2 n(23n^2\epsilon^2)(2+23n^2\epsilon^2)
 \le47 n^3\epsilon^2.
$$
Also $|\|Hs\|^2-(n-2\epsilon s^\top A s)|\le8n^3\epsilon^2$ by expanding $H^2$. Using $s^\top A s=2m-4\,\operatorname{cut}(s)$ yields
$$
 \left|\mathcal R(E)^2-(n/4-\epsilon m+2\epsilon M)\right|
 \le55 n^3\epsilon^2/4<.014\epsilon .
$$

A threshold halfway between consecutive encodings decides the cut question. For approximation, $\mathcal R(E)^2<n$ and relative norm error at most $\epsilon/(10n)$ gives absolute squared error below $.3\epsilon$. Rounding still recovers $M$ exactly, and the requested inverse precision is polynomial in $n$. This proves both assertions. The same construction transfers to the 1-strongly convex, 4-smooth setting for the gradient error of the curvature-centered interpolant by subtracting $1.25\|x\|^2$ and dividing by 1.5. It makes no complexity claim about choosing a safe step, which has a different objective.
