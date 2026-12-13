# Detecting strict descent with all readings

This test works for arbitrary sites, including dependent ones. It decides whether **any** strictly improving output can be certified from one feasible transcript. Its step need not maximize the size of that improvement. For relevant special cases see the [simplex step](step.md). The certificate below does not require choosing a simplex or checking its angles.

## An exact threshold that needs every reading

Let $m=k-1\ge2$, $d\ge2k$, and $0<t\le\min(1,4m/9)$. The sites besides zero are
$$
 x_j=t e_j\quad (1\le j\le m),\qquad
 x_a=(t/m)\sum_{j=1}^{m+1} e_j .
$$
Use exact reports from
$$
 f(x)=\tfrac12\|x\|^2+\tfrac{9t}{4m} x_{m+1}.
$$
This objective has legal minimizer and arbitrarily small initial gap as $t\downarrow0$. Analyze the same reports with possible per-reading error $\delta$, including the report zero at zero.

Every proper subset of paid readings admits an exact fit minimized at zero. Omit $a$ and use the identity Hessian. Omit $j\le m$ and add $1.5(v^\top x)^2$ with a unit vector supported on $j,m+1$ satisfying $(v_j+v_{m+1})^2=3/2$. This also rules out any method that relies exclusively on separately certifying a strict improvement from a smaller subset.

For all readings together put
$$
 R=\sqrt{3/2},\qquad
 h=\frac{R-\sqrt{1-1/(2m)}}{1+1/m},\qquad
 \boxed{\delta_* =\frac{3t^2 h^2}{4m^2}}.
$$
A strictly improving output is guaranteed **if and only if** $\delta<\delta_*$. In the original scaling the cutoff is $c_*=\sqrt d\,\delta_*$. Indeed $v=(h/m,\ldots,h/m,R-h,0,\ldots,0)$ with $m$ equal leading coordinates is unit. For $\delta\ge\delta_*$ the objective
$$
 -\delta+\tfrac12\|x\|^2+1.5(v^\top x)^2
$$
is minimized at zero and fits all the reports. Its errors relative to the reports are $-\delta$ at zero and $a$, and $2\delta_*-\delta$ at each $j$. The reverse implication follows by summing a small set of inequalities below.

## Pair inequalities with a shared origin

Let $x_0=0$, $y_0=0$, $r_i=\|x_i\|$, $b_i=y_i-r_i^2/2$, and $e_i=\mathbf 1_{i\ne0}$ in this section. Let $g=\nabla f(0)$ and $\tau=f(0)\in[-\delta,\delta]$. Set
$$
 H(x)=\{f(x)-\tau-g^\top x-\tfrac12\|x\|^2\}/3 .
$$
This is convex and 1-smooth on the whole space with minimum zero at zero. Write $P_i=\nabla H(x_i)$. Firm nonexpansiveness gives $P_0=0$, $\|P_i-x_i/2\|\le r_i/2$. For $D_{ij}=x_i-x_j$, define
$$
 q_{ij}=\tfrac32\|P_i-P_j\|^2-3 P_i^\top D_{ij}
         +b_i-b_j-\delta(e_i+e_j)-\tau(e_i-e_j).
$$
The shared origin term matters when combining inequalities. For all ordered pairs,
$$
 \boxed{q_{ij}\le g^\top D_{ij}.}
$$
Indeed smooth convex interpolation gives $H(x_i)-H(x_j)\le P_i^\top D_{ij}-\|P_i-P_j\|^2/2$, by applying the smooth descent lemma to $H-P_i^\top x$ at $x_j$. The bounds on $P_i$ follow by adding both orders with zero. The report intervals then give the claim.

These inequalities are **exact** as a feasibility test for $g$ without a minimizer-radius constraint. To see sufficiency, take any feasible $P,\tau$ and set
$$
 l_i,u_i=(b_i-\tau e_i-g^\top x_i\mp\delta e_i)/3,
 \qquad
 Q(p)=\max_j\big\{(x_j-P_j)^\top p+\tfrac12\|P_j\|^2-u_j\big\}.
$$
Define $H(x)=\sup_p\{x^\top p-\|p\|^2/2-Q(p)\}$. The maximizing $p$ is unique and 1-Lipschitz in $x$ by monotonicity of $\partial Q$, so $H$ is convex and 1-smooth. The $j$ term alone gives $H(x_j)\le u_j$ by completing the square. Substituting $p=P_i$ gives $H(x_i)\ge l_i$ by every pair inequality. At zero $l_0=u_0=0$ and $P_0=0$ attains the supremum. Restoring the removed terms constructs the claimed objective. In particular, feasibility for $g=0$ gives an objective whose minimizer already lies in the ball.

## Closing the threshold proof

For the example take $K=R/h-1$ and $B=1/(mK-1)$. These obey $K>B>0$. Give ordered pairs $a\to j$, $0\to j$ and $a\to0$ weights $1/m$, $K/m$ and $B$ respectively, for $1\le j\le m$, with $a\to0$ counted once. Their total displacement is
$$
 s=(1+B)x_a-(1+K)\bar x,\qquad \bar x=m^{-1}\sum_{j=1}^m x_j.
$$
The sum on the left of the boxed pair inequality is minimized in $\tau$ at $-\delta$. The total noise subtraction is then $2(1+K)\delta$. Its terms involving $P$ are
$$
 \tfrac32\left[m^{-1}\sum_j (\|P_a-P_j\|^2+K\|P_j\|^2)+B\|P_a\|^2\right]
 -3 P_a^\top ((1+B)x_a-\bar x).
$$
Even if unconstrained, these are minimized at
$$
 P_j=P_a/(1+K),\qquad P_a=\frac{(1+B)x_a-\bar x}{B+K/(1+K)}
 =\frac{Rt}{m}v.
$$
The last equality uses $h^2/m+(R-h)^2=1$. Thus these are precisely the gradients of the normalized rank-one fit at $\delta_*$. At that noise level every weighted inequality is tight for the fit, since $H(x)=(v^\top x)^2/2$ has projection Hessian, the lower endpoints hold at $a$ and the upper endpoints at each $j$. Hence at every noise level the weighted minimum gives
$$
 g^\top s\ \ge\ M=2(1+K)(\delta_*-\delta).
$$
For $M>0$ take $-M s/(4\|s\|^2)$. Its norm is at most one since any compatible original objective has $\|g\|\le4$. Smoothness gives a decrease of at least $M^2/(8\|s\|^2)$. This completes the proof. This is a conditional threshold for these readings, with no claim about the expected gap of a randomized design.

## A search with a checkable certificate at every iteration

For arbitrary sites parameterize $P_i=(x_i+r_i z_i)/2$ for $i>0$ and $\tau=\delta z_0$ with each $z_i$ in a unit ball, $z_0$ scalar. For distinct ordered indices choose
$$
 L_{ij}=\sqrt{\tfrac94(r_i^2+r_j^2)(r_i+r_j)^2+\delta^2(e_i-e_j)^2}.
$$
Use 1 when this expression vanishes. On this product of balls $C$, $q_{ij}/L_{ij}$ is convex and 1-Lipschitz in the product Euclidean norm. Indeed the two vector derivatives with respect to $P_i,P_j$ are $3(P_i-P_j-D_{ij})$ and $3(P_j-P_i)$ and both norms are bounded by $3(r_i+r_j)$.

Let $\gamma=\min_{z\in C}\max_{i\ne j}q_{ij}(z)/L_{ij}$. If $\gamma\le0$, the exact feasibility result supplies a compatible objective minimized at zero. Otherwise the following iteration eventually certifies strict descent. Start at $z^1=0$ and repeat $T$ times.

1. Select a maximizing ordered pair at $z^n$. Write $F_n=q_{ij}/L_{ij}$, $d_n=D_{ij}/L_{ij}$, and $a_n=\nabla F_n(z^n)$.
2. Accumulate $d_n$ and the affine tangent $A_n(z)=F_n(z^n)+a_n^\top(z-z^n)$.
3. Set $z^{n+1}=\Pi_C(z^n-\eta a_n)$, $\eta=\sqrt{(k+1)/T}$.

At any prefix of length $N$, put $s=N^{-1}\sum d_n$ and
$$
 M=N^{-1}\min_{z\in C}\sum A_n(z)
   =N^{-1}\left[\sum A_n(0)-\sum_{i=0}^k \left\|\sum_n (a_n)_i\right\|\right].
$$
Every compatible objective has $g^\top s\ge M$. Any positive $M$ therefore gives the same safe step and gain as above. This check remains valid with approximate pair selection or arbitrary trial points in $C$. Otherwise one can stay at zero. Failure to find a positive certificate in finite time is inconclusive.

For exact pair selection and the stated updates one has
$$
 \gamma-\sqrt{(k+1)/T}\ \le\ M\ \le\ \gamma\qquad(N=T).
$$
For the upper bound evaluate the tangents at a minimizer of the maximum. For the lower bound, the projected update and $\|a_n\|\le1$ give $\sum a_n^\top(z^n-z)\le (k+1)/(2\eta)+T\eta/2$ for every $z\in C$ by telescoping squared distances. Use $F_n(z^n)\ge\gamma$ and minimize the sum of tangents. Thus **strict recovery is complete** with sufficient iterations, though the bound can be large for a small margin.

**Cost in exact arithmetic.** Form the site Gram matrix once. Maintain a Gram matrix of the sites, the vectors $z_i$, their accumulated tangent coefficients, and the current summed displacement. Every changed vector is a linear combination of a constant number of these vectors, since projection onto a unit ball only rescales. Only two vector indices can be active on a step. Updating Gram rows therefore costs $O(k)$ operations. Track displacement coefficients in site coordinates for the eventual output. Only two score rows and columns and the origin row and column can change. A binary tree keyed by pair scores supports updating all affected entries and finding the next maximum in $O(k\log k)$ operations per round. Storage beyond the sites is $O(k^2)$, initialization costs $O(dk^2)$ by direct multiplication. The convergence bound is a worst-case guarantee, without timing claims. In floating point any safety claim needs a conservative lower bound on the final margin, especially near zero.
