# A global extremizer from one simplex projection

For every affinely independent interpolation set and every evaluation point, a function attaining the **sharp absolute error** has the form

$$
f_K(x)=\nu\left(\operatorname{dist}(x,K)^2-\tfrac12\|x\|^2\right).
$$

Here $K$ is a simplex of dimension equal to the number of strictly negative sample weights. One can instead use the negative of this expression with a simplex of dimension one less than the number of positive sample weights. Both dimensions refer to the active sites. A point counts as a zero-dimensional simplex.

The setting is [Cao, Wen and Yuan, §§3–6](https://arxiv.org/pdf/2307.00358v3). The transport bound is the finite version of [Bołbotowski and Bouchitté, Theorems 1.1 and 1.3](https://arxiv.org/pdf/2412.00516). Their §5 also discusses discrete conic optimization. The argument below proves the bound and constructs the attaining simplex directly. The key extra fact for interpolation is that the active points have exactly one affine dependence. For the related transport optimization see [transport.md](transport.md).

## Signed error and orientations

Include the evaluation point $x_0$ with coefficient $-1$ alongside the samples with barycentric coefficients $\ell_i(x_0)$. Drop zero coefficients. Call the positive atoms $x_i$ with masses $p_i>0$ and the negative atoms $y_j$ with masses $b_j>0$, including $y_0=x_0$ with $b_0=1$. Define

$$
D(f)=\widehat f(x_0)-f(x_0)=\sum_i p_i f(x_i)-\sum_j b_j f(y_j),\qquad
G=\sum_i p_i x_i x_i^\top-\sum_j b_j y_j y_j^\top.
$$

The masses on each side sum to $M$, with common barycenter $m$. Write $r$ and $s$ for the numbers of positive and negative atoms. Their affine hull has dimension $r+s-2$, since the $r+s-1$ active samples are affinely independent and contain $x_0$ in their affine hull. The case where $x_0$ equals a sample has zero error and also fits the formulas.

For the class $\operatorname{Lip}(\nabla f)\le\nu$ on the whole Euclidean space, the construction gives

$$
E=\sup_f |D(f)|=\max_f D(f)=D(f_K),\qquad \dim K=s-1.
$$

Negating $f_K$ reverses the sign. Interchanging the two sets of atoms and then negating the resulting function gives another maximizer of $D$, this time using a simplex of dimension $r-1$. Adding any affine function preserves the error.

## An upper bound with a finite certificate

Choose a nonnegative coupling $\pi_{ij}$ with row sums $p_i$ and column sums $b_j$. On each positive entry choose a point $z_{ij}$ with

$$
\sum_j\pi_{ij}z_{ij}=p_i x_i,\qquad
\sum_i\pi_{ij}z_{ij}=b_j y_j. \tag{1}
$$

The two Taylor bounds for $f(z)$ at a base point $u$ have remainders between $\pm\nu\|z-u\|^2/2$. Sum the lower bound at each $x_i$ by rows and the upper bound at each $y_j$ by columns. The linear terms vanish by (1), so

$$
D(f)\le \frac{\nu}{2}\sum_{ij}\pi_{ij}
   \big(\|z_{ij}-x_i\|^2+\|z_{ij}-y_j\|^2\big)
=\nu\left(\frac{\operatorname{tr}G}{2}
   +\sum_{ij}\pi_{ij}\|z_{ij}-x_i\|^2\right). \tag{2}
$$

Minimizing either bound amounts to minimizing $\sum_{ij}\pi_{ij}\|z_{ij}\|^2$. Use moment variables $q_{ij}=\pi_{ij}z_{ij}$, so the constraints are linear in $(\pi,q)$. The summand is the closed convex perspective $\|q\|^2/\pi$, equal to zero at $(0,0)$ and infinite for $\pi=0,\ q\ne0$ or $\pi<0$. A strictly feasible point is $\pi_{ij}=p_i b_j/M$ with $z_{ij}=x_i+y_j-m$. An optimum exists by lower semicontinuity and boundedness of sublevel sets, since $\pi_{ij}\le M$ and the cost bounds each $\|q_{ij}\|^2/M$.

The finite convex multiplier theorem applies because the affine constraints meet the interior of the domain. Take row and column moment multipliers $2U_i,2W_j$ and mass multipliers $a_i,c_j$, with signs chosen so that the per-entry Lagrangian is

$$
\frac{\|q\|^2}{\pi}-2(U_i+W_j)\cdot q+(a_i+c_j)\pi.
$$

Minimizing first in $q$ then over $\pi\ge0$ gives

$$
\|U_i+W_j\|^2\le a_i+c_j.
$$

On every positive entry equality holds and $z_{ij}=U_i+W_j$. Expanding the square yields scalars $A_i=(a_i-\|U_i\|^2)/2$ and $B_j=(c_j-\|W_j\|^2)/2$ satisfying

$$
U_i\cdot W_j\le A_i+B_j,\qquad
U_i\cdot W_j=A_i+B_j\ \text{if }\pi_{ij}>0. \tag{3}
$$

## Turning the certificate into a function

Write $\bar W_i=\sum_j\pi_{ij}W_j/p_i$ and $\bar U_j=\sum_i\pi_{ij}U_i/b_j$. Then (1) gives

$$
x_i=U_i+\bar W_i,\qquad y_j=\bar U_j+W_j.
$$

All the atoms lie in the sum of the two affine hulls of the $U_i$ and $W_j$. This sum has dimension at most $(r-1)+(s-1)$, exactly the dimension already required by the atoms. Thus both vertex families are affinely independent and their direction spaces are complementary inside the active span.

Choose a translation $h$ satisfying

$$
h\cdot(W_j-W_{j_*})=B_j-B_{j_*}
$$

for one fixed $j_*$ and every $j$. Affine independence of the $W_j$ guarantees solvability. Set $K=h+\operatorname{conv}\{W_j\}$ and let $P_K$ denote Euclidean projection. Equation (3) says that every supported $W_j$ in row $i$ maximizes $(U_i-h)\cdot W$ over the convex hull. Thus $U_i-h$ is an outward normal at each such vertex after translation, and also at their weighted average. The projection criterion $(x-P_Kx)\cdot(v-P_Kx)\le0$ for every $v\in K$ now gives

$$
P_K z_{ij}=h+W_j,\quad P_K x_i=h+\bar W_i,\quad P_K y_j=h+W_j. \tag{4}
$$

The last identity follows because $\bar U_j-h$ is an average of normals at the same vertex. Only supported pairs matter in (4).

The squared distance is differentiable with gradient $2(x-P_Kx)$. Consequently $\nabla f_K=\nu(I-2P_K)$ is $\nu$-Lipschitz by firm nonexpansiveness of projection, which follows by adding the projection inequalities for two points. In each row the residual $z_{ij}-P_Kz_{ij}=U_i-h$ is constant, including at $x_i$. Hence the squared distance is constant there and the lower Taylor bound is attained. In each column the projected point is constant, including at $y_j$. The squared distance there is a quadratic about that common point and the upper Taylor bound is attained. This proves equality in (2). The same projection identity also shows that $f_K$ is piecewise quadratic, since projection onto a simplex agrees with affine projection onto the relevant face on each region.

For globally 1-strongly convex, 4-smooth objectives the signed interval becomes

$$
\frac54\operatorname{tr}G+\left[-\frac{3E}{2\nu},\frac{3E}{2\nu}\right].
$$

Indeed subtracting $5\|x\|^2/4$ centers the Hessian bounds at $\pm 3/2$. The same equivalence for Lipschitz gradients follows by mollification and passage to the limit. Both endpoints are attained by adding $\pm 3f_K/(2\nu)$ to that quadratic. An affine adjustment places the minimizer anywhere prescribed and fixes a single reference value. This statement concerns the error at fixed sites.

## Exact tetrahedron

Take

$$
x_1=(1/2,1,1),\qquad x_2=(1/2,-1,-1),\qquad
x_3=(-1/2,1,-1),\qquad x_4=(-1/2,-1,1).
$$

Weights $(31,-5,31,31)/88$ give $x_0=(-9/44,9/22,9/22)$. For rows $1,3,4$ and columns $0,2$ use

$$
\pi=\frac{1}{176}\begin{pmatrix}62&0\\57&5\\57&5\end{pmatrix},\qquad
t=(1,-1,-1),\quad W_0=0,\quad W_2=\frac{62}{57}t,\quad
U_i=x_i-\frac{\pi_{i2}}{p_i}W_2.
$$

This gives the required row means. For column 2 the mean is $(x_3+x_4)/2+t=x_2$, forcing the other column mean to be $x_0$. The inner products $t\cdot U_i$ are $-3/2,-29/38,-29/38$. With $h=-29t/114$ the vector $U_1-h$ exposes $W_0$ and $U_3-h,U_4-h$ are perpendicular to $W_2$. Thus (4) holds for the segment

$$
K=\{ut/3:-29/38\le u\le 5/2\}.
$$

Writing $a=-29/38$, $b=5/2$, the distance function gives the following extremizer up to affine terms,

$$
f(x)=\frac{\nu}{2}\|x\|^2-\frac{\nu}{3}
\left((t\cdot x-a)_+^2-(t\cdot x-b)_+^2\right).
$$

All five sites satisfy $t\cdot x\le b$, so the last hinge can also be dropped while preserving the error and gradient bound. Put $\alpha_i=\pi_{i2}/p_i$. The increment in (2) over $\nu\operatorname{tr}G/2$ divided by $\nu$ is

$$
\sum_i p_i\alpha_i(1-\alpha_i)\|W_2\|^2=\frac{155}{836}.
$$

Here $\operatorname{tr}G/2=3627/3872$ and the sole negative eigenvalue of $G$ is $-31/176$ with eigenvector $(3,-2,-2)$. The best quadratic takes the sign of $G$ for its Hessian, scaled by $\nu$. Thus

$$
\frac E\nu=\frac{82553}{73568},\qquad
\frac{E_{\rm quad}}\nu=\frac{4309}{3872},\qquad
\frac{E-E_{\rm quad}}\nu=\frac{31}{3344}.
$$

Run [example.py](example.py) with Python 3 for a rational-arithmetic check of the geometry, transport, projection, error and strict gap.
