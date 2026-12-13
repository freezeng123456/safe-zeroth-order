# A fixed approximation gap for the largest gradient error

Fix any radius $\delta>0$. For some constant $\eta=\eta(\delta)>0$, estimating the worst Euclidean gradient error $\mathcal R(E)$ to relative error $\eta$ is NP-hard even when

* the simplex has rational vertices $0,E_1,\ldots,E_n$ and strictly acute dihedral angles,
* the edge matrix satisfies $\|E-I\|_{\rm op}<\delta$, and
* the gradient is evaluated at the sampled vertex $0$.

This holds for both the full class $\operatorname{Lip}(\nabla f)\le1$ on $\mathbb R^n$ and its quadratic subclass. Thus neither problem admits a polynomial-time approximation scheme unless P = NP. The [simpler reduction](complexity.md) rules out a fully polynomial scheme using inverse-polynomial accuracy. Here bounded degrees keep the error per vertex small enough to distinguish two cut sizes separated by a fixed fraction of the graph. The required accuracy can depend on the fixed radius.

## The source of the gap

We use the cubic Max Cut promise in [Chuzhoy and Khanna, *Polynomial Flow-Cut Gaps and Hardness of Directed Cut Problems*, §5, Theorem 5.1](https://www.cis.upenn.edu/~sanjeev/papers/journal_dir_multicut.pdf#page=24), attributed there to [Alimonti and Kann](https://www.sciencedirect.com/science/article/pii/S0304397598001583). Their graphs are undirected and unweighted, with every degree between 1 and 3. Hence the number $m$ of edges satisfies $n/2\le m\le 3n/2$, and the adjacency matrix $A$ has zero diagonal and maximum absolute row sum at most 3. For fixed constants $\alpha>\beta>0$ it is NP-hard to distinguish maximum cut size $M\ge\alpha m$ from $M\le\beta m$. We may take both thresholds rational by moving them strictly inside the cited gap.

Put $\Delta=\alpha-\beta$. Fix a positive rational
$$
 \epsilon<\min\{1/1000,\ \delta/10,\ \Delta/1000\}.
$$
All these constants are independent of $n$.

## A rational acute simplex

Write $\|\cdot\|_\infty$ for the maximum absolute row sum of a matrix, which bounds its operator norm for symmetric matrices. Set
$$
 C=2\epsilon A+\epsilon^2\mathbf1\mathbf1^\top/n,\qquad
 k=\left\lceil\log_2(8n/\epsilon^2)\right\rceil,\qquad
 H=\sum_{\ell=0}^k \binom{1/2}{\ell}(-C)^\ell,\qquad E=H^{-1}.
$$
Approximating the square root directly controls the off-diagonal signs of the Gram matrix $H^2$. Indeed $\|C\|_\infty\le7\epsilon<1/2$ and all absolute binomial coefficients are at most one. For $S=(I-C)^{1/2}$ the tail has norm $\|H-S\|_\infty\le2^{-k}\le\epsilon^2/(8n)$. Both $H$ and $S$ have row norm at most 2. Consequently
$$
 \|H^2-(I-C)\|_\infty\le\epsilon^2/(2n).
$$
Each off-diagonal entry of $I-C$ is at most $-\epsilon^2/n$, and every row sum is at least $1-7\epsilon$. Thus $H^2$ has strictly negative off-diagonal entries and positive row sums. The nonbase barycentric gradients are the rows of $H$, and the base gradient is minus their sum. All distinct pairs have negative inner product, proving strict acuteness.

The terms of degree two and higher in $H$ have total row norm at most $(7\epsilon)^2/(1-7\epsilon)\le50\epsilon^2$. Hence $\|I-H\|_\infty\le4\epsilon$. The inverse series yields
$$
 \|E-I\|_\infty\le5\epsilon,\qquad
 \|E-I-\epsilon A\|_\infty
 \le \epsilon^2/2+50\epsilon^2+\frac{16\epsilon^2}{1-4\epsilon}
 \le70\epsilon^2 .
$$
In particular the inverse exists and the required distance to $I$ holds. The construction is polynomial time with rational arithmetic. The degree is $O(\log n)$, the entries of $C$ share an $O(\log n)$-bit denominator, and the binomial coefficients have common denominator dividing $2^k k!$. Clearing denominators and bounding minors then gives polynomial bit lengths for the inverse.

## Preserving the cut gap

Use the two vectors $z_i^+(s)=s_i(E^2)_{ii}$ and $z_i^-(s)=(E\operatorname{diag}(s)E)_{ii}$ for signs $s\in\{-1,1\}^n$. The [Taylor upper bound and diagonal quadratic lower bound](complexity.md#a-narrow-interval-encodes-the-cut) give
$$
 \tfrac14\max_s\|Hz^-(s)\|^2\le\mathcal R(E)^2
 \le\tfrac14\max_s\|Hz^+(s)\|^2 .
$$
As $A$ has zero diagonal, $|E_{ii}-1|\le70\epsilon^2$. Expanding around $I$ gives $\|z^\pm(s)-s\|_\infty\le(2\cdot70+5^2)\epsilon^2=165\epsilon^2$. In Euclidean norm this implies
$$
 \left|\|Hz^\pm(s)\|^2-\|Hs\|^2\right|
 \le (1+4\epsilon)^2 n(165\epsilon^2)(2+165\epsilon^2)
 \le 340n\epsilon^2 .
$$
Also $\|H^2-(I-2\epsilon A)\|_{\rm op}\le 2\epsilon^2$, so $\|Hs\|^2$ differs from $n-2\epsilon s^\top A s$ by at most $2n\epsilon^2$. As $s^\top A s=2m-4\,\operatorname{cut}(s)$, both classes satisfy
$$
 \left|\mathcal R(E)^2-(n/4-\epsilon m+2\epsilon M)\right|\le90n\epsilon^2 .
$$

The two nominal thresholds $n/4-\epsilon m+2\epsilon\alpha m$ and $n/4-\epsilon m+2\epsilon\beta m$ differ by $2\epsilon\Delta m\ge\epsilon\Delta n$. The last display incurs less than $0.09\epsilon\Delta n$ error. Since $\mathcal R(E)^2<n$, a relative norm estimate with $\eta=\epsilon\Delta/20$ adds at most $3\eta n=0.15\epsilon\Delta n$ error after squaring. Comparing the squared estimate with the midpoint of the two nominal thresholds decides the promise problem. This proves hardness at a fixed accuracy for every fixed positive radius.
