# Gaussian distance to simultaneous chord constraints

Fix a finite set $X\subset\mathbb R^d$ of $n$ sites and let $g\sim\gamma_d=N(0,I_d)$. Define
$$
 K_X(a)=\{z:\ |\langle z,x-y\rangle|\le a\|x-y\|
                   \text{ for all }x,y\in X\},\qquad
 H_X(a)=-\log\gamma_d(K_X(a)),\qquad
 R_X(a)=\mathbb E\,\operatorname{dist}(g,K_X(a))^2 .
$$
Repeated sites can be dropped. The estimates below are uniform over all fixed designs and apply conditionally if the Gaussian remains standard given the sites. This distinction matters for feedback. For example, a site $g/\|g\|$ paired with zero would force displacement at least $(\|g\|-a)_+$.

**Consequence for a finite query budget.** For $n\le d+1$ and $a\to\infty$ at any speed, $H_X(a)=o(d)$ and $R_X(a)=o(d)$. The [short proof](#1-the-short-proof) suffices. The [sharper estimate](#2-the-sharp-exponential-rate) also identifies the dependence on the number of sites up to polynomial factors in $a$.

Two Gaussian inequalities will be used. By the [Šidák–Khatri inequality in slab form](https://arxiv.org/pdf/2407.15684#page=2), intersecting a symmetric convex set with a slab $|\langle g,v\rangle|\le u\|v\|$ increases its negative log probability by at most
$$
 \ell(u)=-\log\Pr\{|N(0,1)|\le u\}.
$$
For $u\ge1$, $\ell(u)\le C u^{-1}e^{-u^2/2}$. For $0<u\le1$, $\ell(u)\le C+|\log u|$. Constants $C,c>0$ below are absolute and can change between displays.

The Gaussian conditioned on $K_X(a)$ has relative entropy $H_X(a)$ with respect to $\gamma_d$. Every coupling with this conditional law moves $g$ at least its distance to the set. Thus [Talagrand's Gaussian transport inequality](https://arxiv.org/pdf/1806.06389#page=1) gives
$$
 R_X(a)\le 2H_X(a). \tag{1}
$$

## 1. The short proof

**Select anchors.** For $1\le m\le n$ choose $m$ sites uniformly without replacement. For each site $x_i$ let $b_i$ be a nearest anchor and $r_i=\|x_i-b_i\|$. Call a pair short if its length $D_{ij}=\|x_i-x_j\|$ is strictly less than $\max(r_i,r_j)$. There is a choice with at most $n(n+1)/(m+1)$ short pairs. Indeed, in the distance ordering from a site, with ties broken arbitrarily, the first anchor has expected rank $(n+1)/(m+1)$ by symmetry of the $m+1$ gaps. Count the sites strictly closer than that anchor and sum over starting sites.

Every other pair can be joined through $b_i,b_j$ with the three successive lengths at most $D_{ij},3D_{ij},D_{ij}$. Zero lengths require no constraint.

**Halve recursively.** To enforce the chord bound $a$ choose $m=\lfloor n/2\rfloor$ and the above anchors when $n\ge2$. Impose threshold $a/5$ on every short pair and every edge $(x_i,b_i)$. Enforce threshold $a/5$ on the entire anchor set by recursion. The three lengths sum to at most $5D_{ij}$ for each remaining pair, so the triangle inequality gives the required bound. Stop at a singleton. At level $j$ the number of directly imposed slabs is at most $Cn2^{-j}$. In particular
$$
 H_X(1)\le Cn\sum_{j\ge0}2^{-j}\ell(5^{-j-1})\le Cn . \tag{2}
$$
The same sum with $\ell(a5^{-j-1})$ tends to zero after division by $n$ as $a\to\infty$, by dominated convergence.

**Thin once before halving.** For $a\ge6$, take $m=\lfloor n e^{-a^2/4}\rfloor$. If $m=0$, all pairs together cost at most $n^2\ell(a)\le Cn e^{-a^2/4}$. Otherwise impose threshold $1$ on the anchor set, $a$ on the short pairs and $(a-3)/2$ on each edge to the nearest anchor. For all remaining pairs the three contributions add to at most $aD_{ij}$. Apply (2) first, then add the other slabs one by one. This proves
$$
 H_X(a)
 \le Cm+\frac{n(n+1)}{m+1}\ell(a)+n\ell((a-3)/2)
 \le Cn\big(e^{-a^2/4}+e^{-(a-3)^2/8}\big).
$$
Enlarging the constant using (2) gives a convenient bound at all thresholds $a\ge1$,
$$
 H_X(a)\le Cn e^{-a^2/32}. \tag{3}
$$

## 2. The sharp exponential rate

For $a\ge2$ put
$$
 M(n,a)=\min\{n^2e^{-a^2/2},\, n e^{-a^2/4}\}.
$$
For every $n\ge2$ and $d\ge n-1$ the orthogonal design $X_*=\{0,e_1,\ldots,e_{n-1}\}$ satisfies
$$
 c a^{-4}M(n,a)\le R_{X_*}(a)
 \le \sup_{|X|=n} R_X(a)
 \le 2\sup_{|X|=n} H_X(a)
 \le C a^2 M(n,a). \tag{4}
$$
The upper bounds hold in every dimension. Both worst-case quantities therefore have logarithm $\log M(n,a)+O(\log a)$ uniformly in the number of sites when $n\le d+1$. The two terms in $M$ cross at $\log n=a^2/4$. The proof leaves a polynomial gap in $a$.

### Controlling all chords in a small subspace

Suppose $Y$ consists of at most $n$ points in an $m$-dimensional subspace, $1\le m\le n$. Applying (3) there at $A=\sqrt{32\log(en/m)}$ costs at most $Cm$. For any measurable $B$ in the subspace and $0<s\le1$, $\gamma_m(sB)\ge s^m\gamma_m(B)$ by the Gaussian density formula. Since $K_Y(1/a)$ restricted to this subspace is the dilation of $K_Y(A)$ by $1/(aA)$, we get
$$
 H_Y(1/a)\le Cm+m\log\!\big(a\sqrt{32\log(en/m)}\big). \tag{5}
$$
For $m=0$ the cost is zero.

### Selecting the subspace

Let $\delta=a^{-2}$ and $t=\lceil a^3 e^{a^2/4}\rceil$. The direct bound $H_X(a)\le n^2\ell(a)$ proves the first term of the upper estimate in (4). When $n<t$ it also gives $H_X(a)\le Cna^2e^{-a^2/4}$. Assume henceforth $n\ge t$.

Take $\lfloor n/t\rfloor$ anchors by Section 1. Set aside the at most $Cnt$ short pairs. Start with $P$ the orthogonal projector onto the span of the anchors, and write $y_i=(I-P)x_i$. As we enlarge the subspace these residuals satisfy
$$
 \|y_i\|\le r_i,\qquad \max(r_i,r_j)\le D_{ij}
 \quad\text{on pairs still under consideration}.
$$
Call such a pair bad if
$$
 \|y_i\|^2+\|y_j\|^2>(1+\delta)D_{ij}^2 . \tag{6}
$$
Since $\|y_i-y_j\|\le D_{ij}$, a bad pair satisfies $\langle y_i,y_j\rangle>\delta D_{ij}^2/2$. Both residuals are nonzero.

As long as a vertex $i$ has at least $t$ bad neighbors, add the direction $y_i$ to the subspace, update $P$ and the residuals, and recompute the bad pairs. The potential
$$
 \sum_{j:r_j>0}\frac{\|y_j\|^2}{r_j^2}
$$
starts at most $n$. Every summand is nonincreasing. For each bad neighbor $j$ of the selected vertex its decrease is
$$
 \frac{\langle y_i,y_j\rangle^2}{\|y_i\|^2 r_j^2}
 \ge \frac{\delta^2 D_{ij}^4}{4\|y_i\|^2 r_j^2}
 \ge \frac{\delta^2}{4}.
$$
Thus the final rank $m$ satisfies
$$
 m\le \frac{n}{t}+\frac{4n}{t\delta^2}\le 5na e^{-a^2/4}. \tag{7}
$$
Set aside the remaining bad pairs, fewer than $nt/2$ in number.

### Assembling the constraints

Impose the following three conditions on $g$.

1. All chords of $PX$ obey threshold $1/a$ relative to their projected lengths.
2. Every pair set aside obeys threshold $a$ relative to its original length.
3. For every $i$, $|\langle g,y_i\rangle|\le B\|y_i\|$, where $B=(a-1/a)/\sqrt{2(1+\delta)}$.

For any other pair, (6) fails, so $\|y_i\|+\|y_j\|\le\sqrt{2(1+\delta)}D_{ij}$. The projected and residual parts together give the desired threshold $a$.

The first condition costs at most $Cna^2e^{-a^2/4}$ by (5) and (7). In detail, the right side of (5) increases with $m$ on $[1,n]$. For large $a$ substitute $5na e^{-a^2/4}$, giving $Cna e^{-a^2/4}\log a$. On bounded $a$ use $m\le n$. Add the other slabs by Šidák–Khatri. Their total cost is at most
$$
 Cnt\ell(a)+n\ell(B)\le Cna^2 e^{-a^2/4},
$$
since $B^2/2\ge a^2/4-3/4$ and $B$ is bounded away from zero for $a\ge2$. This proves the upper estimate.

### Orthogonal sites give both lower regimes

For $k=n-1\ge2$ split the first $k$ coordinates into groups of sizes $\lfloor k/2\rfloor,\lceil k/2\rceil$. In the first count the entries $g_i>a/\sqrt2+1/a$, and in the second count those $g_j<-a/\sqrt2-1/a$. The two counts $U,V$ are independent binomials with common success probability
$$
 p=\Pr\{N(0,1)>a/\sqrt2+1/a\}\asymp a^{-1}e^{-a^2/4}.
$$
Match $\min(U,V)$ disjoint pairs. Every $z\in K_{X_*}(a)$ has $z_i-z_j\le\sqrt2 a$, so correcting each matched pair costs at least $2/a^2$ in squared distance.

For $kp\le12$, the probability both counts are positive is at least $(1-e^{-kp/3})^2\ge c(kp)^2$. For $kp>12$, both counts exceed $kp/6$ with probability at least $(1-e^{-kp/24})^2$ by the binomial lower tail bound and independence. Therefore
$$
 R_{X_*}(a)\ge \frac{c}{a^2}\min\{(kp)^2,kp\}
 \ge c a^{-4} M(n,a).
$$
For $k=1$ use the event $g_1>a+1/a$, with probability at least $c a^{-1}e^{-a^2/2}$ and squared displacement at least $a^{-2}$. This completes (4).
