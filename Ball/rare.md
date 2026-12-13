# How rarely can a useful private batch worsen the origin?

[Model](README.md) · [Batch confidence guarantee](confidence.md) · [Every-run safety](safety.md) · [Gaussian chord bound](chords.md)

Use $k=\lfloor d/2\rfloor$ new calls, $\delta=c/\sqrt d$ and $a=d\delta=c\sqrt d$. The clean objective on $\mathbb R^d$ is 1-strongly convex with 4-Lipschitz gradient and an unconstrained minimizer in the closed unit ball. It is fixed before the learner draws its private randomness. The initial report is zero at the origin. A single private batch chooses all query sites before receiving new answers. Allow arbitrary joint distributions of the sites, repetitions, clusters and measurable decisions. All sites and the output $X$ lie in the unit ball. Each error may depend on the current site and the past, with magnitude at most $\delta$.

**Theorem.** Fix $0<\gamma\le1$. There are constants $A_\gamma,C_\gamma,d_\gamma$ such that for $d\ge d_\gamma$ and $A_\gamma\le a\le\sqrt d$, any such batch with worst expected objective gap at most $2-\gamma$ and
$$
 \Pr\{f(X)>f(0)\}\le p
$$
for every fixed admissible objective and causal error rule must satisfy
$$
 \boxed{\displaystyle
 \log(1/p)\le C_\gamma d^2\min\left\{\log d,\frac{(\log d)^3}{a^2}\right\}.} \tag{1}
$$
In particular $p>0$. All logarithms are natural.

For $1\ll a\ll\sqrt d$, the [confidence algorithm](confidence.md) gives a constant improvement at $\log(1/p)$ of order $d/c^2=d^2/a^2$. Here the constant multiplying that scale must be sufficiently small. If $\log(1/p)\gg(d/c^2)(\log d)^3$, (1) forces the constrained batch minimax gap to tend to 2. Indeed any fixed improvement on a subsequence would contradict (1), and always returning zero gives gap at most 2. The bounds leave a logarithmic gap.

The key difficulty is that a different objective for each private draw could explain the answers and make the output unsafe. For positive $p$ this observation alone gives no lower bound. We give one distribution on fixed alternatives that puts enough probability on compatible objectives for **each** of a large set of batches.

## 1. One exact experiment and a test for alternatives

Let $\tau=\gamma/128$. Fix a unit vector $u$ for the moment and write
$$
 P=I-uu^\top,\qquad
 Q_u(x)=\tfrac54\|x\|^2+\tfrac34(u^\top x)^2,\qquad
 f_u(x)=Q_u(x)-4u^\top x .
$$
Use exact replies under $f_u$. Its minimizer is $u$ and its initial gap is 2. Pad shorter batches with zeros, and include $x_0=0$ among the $n=k+1\le d$ sites. Call a batch good if there exists $v$ with $\|v\|\le1$, $\|u-v\|\le\tau$ and, for every chord $z=x_i-x_l$,
$$
 |u^\top z|\le\tfrac12\|z\|,\qquad
 |v^\top z|\le b\|z\|/\sqrt d . \tag{2}
$$
Here $b\ge2$ is a constant depending only on $\gamma$.

We can choose $b$ and then $u$ so that the private probability of a good batch is at least $1-\tau$. To see this, first draw $u=g/\|g\|$ from an independent standard Gaussian $g$. Conditional on the sites the first chord condition fails with probability $O(d^2e^{-\Omega(d)})$ by spherical tails. Project $g$ onto the [chord constraint set](chords.md) at threshold $b/2$ and divide by $\|g\|$ to obtain $v$. Projection does not increase the norm since the set contains zero. On $\|g\|\ge\sqrt d/2$ the second condition holds, and the squared distance $\|u-v\|^2$ is at most four times the squared projection displacement divided by $d$. Equations (1) and (3) of that proof and Markov's inequality bound the total failure probability by
$$
 O(d^2 e^{-\Omega(d)})+C\tau^{-2} e^{-b^2/128}.
$$
Choose $b$ to make the second term at most $\tau/2$, then take $d$ large. Averaging gives a fixed $u$. The good set is measurable since the witness $v$ ranges over a compact ball and the conditions are closed.

Under the exact replies the expected improvement is at least $\gamma$, while $f_u(0)-f_u(X)\le4\|X\|$. Since $\|X\|\le1$,
$$
 \Pr\{\text{good batch and }\|X\|>12\tau\}
 \ge \gamma/4-13\tau\ge\gamma/8 . \tag{3}
$$

For this fixed $u$ we seek a distribution on admissible $F$ with $F(0)=0$, independent of the private draw. For every good batch require probability at least $q$ of the event
$$
 \|\nabla F(0)\|\le5\tau,\qquad
 |F(x_i)-f_u(x_i)|\le\delta\quad(0\le i\le k). \tag{4}
$$
For each fixed $F$ precommit to the causal reply
$$
 Y(x)=\operatorname{clip}_{[F(x)-\delta,F(x)+\delta]} f_u(x).
$$
The initial report is zero. On (4) the entire transcript agrees with the exact experiment for that private draw, including the output if all private bits are coupled. Strong convexity gives
$$
 F(X)-F(0)\ge \tfrac12\|X\|^2-5\tau\|X\|>0
 \quad\text{when }\|X\|>12\tau .
$$
Integrating the violation indicator over the independent alternative and private draw in both orders gives
$$
 p\ge(\gamma/8)q . \tag{5}
$$
The witness $v$ and any later construction used to bound the mass of (4) may depend on the sites. The distribution and reply rule in this argument are fixed first.

For a good batch define
$$
 y_i=Px_i,\qquad t_i=-4v^\top x_i,\qquad L=5b/\sqrt d .
$$
Since $\|Pz\|\ge\sqrt3\|z\|/2$ on the chords, these labels are $L$-Lipschitz in $y_i$, with $t_0=0$ and $|t_i|\le L$. Repeated projected sites have identical labels.

## 2. A finite net for the first bound

Assume $a\ge1000b^2$. Cover the unit ball by a Euclidean $\delta/64$-net of size at most $(1+128/\delta)^d$ by the disjoint ball volume argument. Assign each ordered batch to nearest net points, breaking ties by index. For each cell containing a good batch choose one such batch and a witness $v$ satisfying (2). Use the [smooth extension in Section 2 of the safety proof](safety.md) with slope $L$. It supplies $H$ with $H(0)=0$, $\nabla H(0)=0$, gradient Lipschitz constant at most one and errors at most $10L^2=250b^2/d\le\delta/4$ on the representative labels.

Use one objective per occupied good cell,
$$
 F(x)=Q_u(x)-4(u-v)^\top x+H(Px).
$$
It has curvature 4 along $u$, curvature in $[3/2,7/2]$ on $u^\perp$ and gradient norm at zero at most $4\tau$. Its minimizer lies in the unit ball since strong convexity bounds the distance to the minimizer by that gradient norm. Both $F$ and $f_u$ are 8-Lipschitz on the ball. Moving each site within its cell changes the difference by at most $16\delta/32=\delta/2$. Thus (4) holds throughout that cell. The uniform distribution over representatives works with
$$
 -\log q\le dk\log(1+128/\delta)=O(d^2\log d). \tag{6}
$$

## 3. A smooth fit in finite feature spaces

For the other bound we first construct a fit for any one good batch. Section 4 turns its size estimates into a probability under a distribution that works for all good batches. Constants denoted by $C$ below are absolute and may increase between estimates. Take $d$ sufficiently large after fixing $b$.

Set $r_j=(2/3)^j$ and let $J$ be the first index with $r_J\le\delta/(128L)$. Since $1\le a\le\sqrt d$,
$$
 1\le J=O(\log d),\qquad
 r_J>\delta/(192L)\ge1/(960b\sqrt d).
$$
For $1\le j\le J$ define finite-dimensional unit features
$$
 N_j=\lceil400(\log d)/r_j^2\rceil,\qquad
 \phi_j(\xi)=\bigotimes_{i=1}^d
 \big(\cos(\xi_i/2),\sin(\xi_i/2)\big)^{\otimes N_j},\qquad
 \psi_j(\xi)=\bigotimes_{l=1}^j\phi_l(\xi).
$$
Write $M_j=\sum_{l=1}^j N_l$ and $\lambda_j=2/\sqrt{M_j}\asymp r_j/\sqrt{\log d}$ by geometric summation. On the unit ball,
$$
 0\le\langle\phi_j(\xi),\phi_j(\zeta)\rangle
 =\prod_i\cos((\xi_i-\zeta_i)/2)^{N_j}
 \le e^{-N_j\|\xi-\zeta\|^2/8}
$$
by $\log\cos t\le-t^2/2$ for $|t|\le1$.

For $0\le m\le3$ all directional derivatives of $\psi_j$ of order $m$ on unit directions have norm at most $C_m\lambda_j^{-m}$, globally. Indeed the inner product kernel of $\psi_j$ is $\mathbb E\cos\langle S,y-z\rangle$ where each coordinate of $S$ is half the sum of $M_j$ independent signs, independently across coordinates. Differentiating in both arguments at $y=z$ gives the squared derivative norm on directions $w_1,\ldots,w_m$ as $\mathbb E\prod_l\langle S,w_l\rangle^2$. Each unit-direction moment of order $2m$ is at most $C_m M_j^m$ by the sign moment generating function and $\cosh t\le e^{t^2/2}$. Apply Hölder's inequality. The same estimates hold for $\psi_j\otimes\psi_j$ by doubling $M_j$.

### Binary comparisons that tolerate nearby sites

At each scale compare an unknown label with a scalar $s$. Write $\phi_{j,i}=\phi_j(y_i)$ and form the symmetric matrices
$$
 S_{j,s}=\sum_{i:t_i\ge s}\phi_{j,i}\phi_{j,i}^\top,\qquad
 D_{j,s}=S_{j,s}(S_{j,s}+d^{-4}I)^{-1}.
$$
Define $E_{j,s,+}=D_{j,s}$ and $E_{j,s,-}=I-D_{j,s}$. Both are positive semidefinite and their sum is the identity. For a site $i$ use $\langle\phi_{j,i},E_{j,s,\pm}\phi_{j,i}\rangle$ as probabilities for a sign. Then
$$
 \Pr_i\{-\mid j,s\}\le d^{-4}\quad(t_i\ge s),\qquad
 \Pr_i\{+\mid j,s\}\le d^{-95}\quad(t_i\le s-Lr_j). \tag{7}
$$
Indeed, in the first case $S_{j,s}\succeq\phi_{j,i}\phi_{j,i}^\top$, so order reversal under inversion bounds the quadratic value of $I-D_{j,s}=d^{-4}(S_{j,s}+d^{-4}I)^{-1}$ by $d^{-4}$. In the second case all included sites are at least $r_j$ away. The bound $D_{j,s}\preceq d^4 S_{j,s}$ and the feature inner products give probability at most $d^4n\exp(-N_j r_j^2/4)\le d^{-95}$.

For a fixed site start at $s_0=0$. At level $j$ draw a sign $\epsilon_j\in\{-1,1\}$ with the probabilities just defined at $s=s_{j-1}$ and set
$$
 B_j=2Lr_j,\qquad s_j=s_{j-1}+B_j\epsilon_j .
$$
These auxiliary comparisons construct the fit. They make no oracle calls. With probability at least $1-Jd^{-4}$ every comparison with $|t_i-s_{j-1}|\ge Lr_j$ points toward $t_i$, by (7) conditional on the preceding signs. On this event $|s_j-t_i|\le3Lr_j$ by induction. The old distance is at most $3Lr_{j-1}=4.5Lr_j$. Above the comparison margin the correct step leaves distance at most $2.5Lr_j$, and below the margin either sign gives distance at most $3Lr_j$. On every path $|s_J-t_i|\le L+\sum_jB_j\le5L$.

### Encoding the expected steps by low-rank matrices

For each sign path $\epsilon=(\epsilon_1,\ldots,\epsilon_j)$ compute its partial sums $s_l$ by the same recurrence. Define
$$
 R_\epsilon=\bigotimes_{l=1}^j E_{l,s_{l-1},\epsilon_l},
 \qquad
 \widehat C_j=B_j\sum_{\epsilon\in\{-1,1\}^j}\epsilon_j R_\epsilon .
$$
All $R_\epsilon$ are positive semidefinite and sum to the identity by summing over the last sign repeatedly. Thus $\|\widehat C_j\|_{\rm op}\le B_j$. At $\psi_j(y_i)$ the quadratic value of $R_\epsilon$ is the product of the conditional probabilities, exactly the path probability for site $i$.

Compress $\widehat C_j$ to the span of the $n$ site vectors $\psi_j(y_i)$ and extend by zero on the orthogonal complement, obtaining $C_j$. This keeps the operator norm at most $B_j$ and gives $\|C_j\|_{\rm F}^2\le nB_j^2$ in Frobenius norm. It preserves all the site quadratic values. Consequently for $m_j(y)=\langle\psi_j(y),C_j\psi_j(y)\rangle$ we have $\sum_j m_j(y_i)=\mathbb E_i s_J$. Subtracting the value at the origin gives
$$
 \left|\sum_{j=1}^J[m_j(y_i)-m_j(0)]-t_i\right|
 \le 6Lr_J+10LJd^{-4}<\delta/8 \tag{8}
$$
for large $d$. This uses $t_0=0$, $L=5b/\sqrt d$ and $\delta\ge1/d$.

The derivative estimates and the operator norm bound give
$$
 \|D^m m_j\|_\infty\le C B_j/\lambda_j^m,\qquad 0\le m\le2,
$$
where derivatives use the multilinear operator norm. Geometric summation yields
$$
 \sum_{j=1}^J B_j/\lambda_j^2
 \le C L(\log d)/r_J
 \le C L^2(\log d)/\delta
 \le C b^2(\log d)/a . \tag{9}
$$
The corresponding sum for first derivatives gains a factor at most $\lambda_1=o(1)$.

## 4. A single distribution that assigns mass to these fits

Choose a smooth radial cutoff $\chi$ equal to 1 on the unit ball and zero outside the ball of radius 2, with dimension-independent derivative bounds through order two. A fixed smooth function of $\|y\|^2$ suffices. For $1\le j\le J$ draw independent matrices $W_j$ with independent standard Gaussian entries in the full feature spaces. Fix a sufficiently large absolute constant $K$ and put
$$
 \sigma_j=\frac{\lambda_j^2}{K\sqrt{d\log d}}\sqrt{\frac{r_J}{r_j}},\qquad
 G_j(y)=\sigma_j\langle W_j,\psi_j(y)\psi_j(y)^\top\rangle_{\rm F},
 \quad G=\sum_{j=1}^J G_j,\quad H(y)=\chi(y)[G(y)-G(0)] .
$$
All random vectors here are finite dimensional. Only their probability law is needed.

### Uniform derivative bounds

Set $T_m^2=\sum_{j=1}^J \sigma_j^2\lambda_j^{-2m}$ for $m=0,1,2$. With probability at least $1/2$ all three bounds
$$
 \sup_{\|y\|\le2}\|D^m G(y)\|_{\rm op}
 \le C T_m\sqrt{d\log d} \tag{10}
$$
hold, using absolute value for $m=0$.

For fixed $m$, index the scalar directional derivatives by the point and $m$ unit directions, using the maximum of their Euclidean distances as metric. The standard deviation is at most $C T_m$ by the feature derivative estimates and independence. For increments at distance $s$ it is at most $C T_m s/\lambda_J$ by differentiation in the point and multilinearity in the directions. Take nets of mesh $d^{-3}2^{-l}$, $l\ge0$, each with log cardinality at most $C d(\log d+l)$. Such nets follow by taking products of Euclidean nets. We have $\lambda_J\ge d^{-2}$ for large $d$. At level zero the ordinary Gaussian tail and a union bound control every net value by $C' T_m\sqrt{d\log d}$. For $l\ge1$ apply the same argument to all pairs of successive net points at distance at most $3d^{-3}2^{-l}$. Each increment is then bounded by
$$
 C' T_m\,2^{-l}\sqrt{d(\log d+l)} .
$$
Taking $C'$ sufficiently large makes the failure probability per level and order at most $2^{-l-4}$. Sum the increments along nearest net approximations and use continuity. Summing the failure probabilities proves (10).

The right side of (10) is $O(1/K)$ at $m=2$ since $\sum_j r_J/r_j\le3$, and $o(1)$ at $m=0,1$ by $\lambda_j\le\lambda_1=o(1)$. Choose $K$ so that (10) implies $\|\nabla^2 H\|_\infty\le1/2$ for large $d$, including all cutoff derivatives. Also $\|\nabla H(0)\|=o(1)$ on that event.

### Fitting the prescribed values

Event (10) is symmetric and convex in the Gaussian entries. Intersect it with the slabs
$$
 |G_j(y_i)|\le\delta/(16J)\qquad (1\le j\le J,\ 0\le i\le k).
$$
Each marginal slab has probability at least $d^{-2}$ for large $d$ since $\sigma_j\le1$, $\delta\ge1/d$ and $J=O(\log d)$. The [Šidák–Khatri slab inequality](chords.md) gives the intersection $\mathcal E$ probability at least
$$
 \tfrac12 d^{-2nJ}\ge \exp[-C d(\log d)^2] .
$$
For this batch only, translate $\mathcal E$ by the vector of matrices $(C_j/\sigma_j)_{j=1}^J$. For any symmetric event $\mathcal E$ under a standard Gaussian law, translating by $h$ leaves mass at least $e^{-\|h\|^2/2}\Pr(\mathcal E)$, by pairing opposite points in the density integral and using $\cosh t\ge1$. The translation adds exactly $m_j$ to $G_j$. Its squared length satisfies
$$
 \sum_{j=1}^J\frac{\|C_j\|_{\rm F}^2}{\sigma_j^2}
 \le C n d(\log d) \sum_{j=1}^J \frac{B_j^2 r_j}{\lambda_j^4 r_J}
 \le C n d\, L^2(\log d)^3 \sum_{j=1}^J \frac{1}{r_j r_J}
 \le C b^4 d^2(\log d)^3/a^2 . \tag{11}
$$
The last step uses $\sum_j 1/r_j\le3/r_J$ and $1/r_J<192L/\delta$. Take $a\ge D_\gamma\log d$, where $D_\gamma\ge1$ is large enough for (9), including the cutoff constants, to bound the added Hessian by $1/2$. Its added gradient at zero is $o(1)$. On the translated event we therefore have
$$
 \|\nabla^2 H\|_\infty\le1,\qquad
 \|\nabla H(0)\|\le\tau/2,\qquad
 |H(y_i)-t_i|\le\delta/4 . \tag{12}
$$
The last estimate uses (8) and the slabs at both $y_i$ and zero. The unshifted, batch-independent law assigns (12) probability at least
$$
 \exp[-C_\gamma d^2(\log d)^3/a^2] ,
$$
absorbing the slab cost since $a^2\le d$.

### Completing the alternative

Independently choose $w$ uniformly from a Euclidean $\delta/8$-net of the ball of radius $4\tau$, with centers in that ball and log cardinality $O(d\log d)$. Form
$$
 F(x)=Q_u(x)-w^\top x+H(Px).
$$
If the Hessian bound or the gradient bound in (12) fails, replace $F$ by $f_u$. These two checks do not use the sites or labels. They are measurable, for instance by taking suprema on countable dense sets. Every retained objective has curvature in $[1,4]$ and $\|\nabla F(0)\|\le4\tau+\tau/2<1$, so its unconstrained minimizer is in the unit ball.

For each good batch there is a net point with $\|w-4(u-v)\|\le\delta/8$. On selecting it and satisfying (12), event (4) follows since the site discrepancy is at most $\delta/8+\delta/4$. The net cost is absorbed as above. Thus
$$
 -\log q\le C_\gamma d^2(\log d)^3/a^2
 \qquad\text{if }a\ge D_\gamma\log d . \tag{13}
$$
No measurable choice of the translating matrices as a function of the batch is required. They witness a probability bound separately at each batch for the same measurable event (4) under the same law.

## 5. Combining the ranges

Fix $\gamma$ first, choose $b$ from Section 1, then $A_\gamma=1000 b^2$. Choose $K$ for (10) and $D_\gamma$ for (12), and finally take $d_\gamma$ sufficiently large for all estimates. Use (6) throughout and (13) when available. For $a<D_\gamma\log d$ the second term in the minimum in (1) is at least $(\log d)/D_\gamma^2$, so (6) suffices with an enlarged constant. Substituting into (5) proves (1).
