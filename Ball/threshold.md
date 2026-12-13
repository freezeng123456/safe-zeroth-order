# Exact threshold for a useful number of feedback bits

[Finite menus](menus.md) · [Constructive rules](codebook.md) · [Safety](safety.md)

Use the [same model](README.md#1-exactly-what-the-algorithm-knows) with $k=\lfloor d/2\rfloor$. After fixing the private tape, the reports may select at most $2^B$ different complete sequences of query sites. The final output may use real-valued reports and must protect the starting point on every run. Write G for 2 minus the minimax expected gap in this class. Let
$$
 t=\sqrt{2B\log(2)/d},\qquad
 \delta=c/\sqrt d,\qquad a=c\sqrt d,\qquad
 \lambda_d=\delta/t^2=a/(2B\log 2).
$$
Assume $\log d\ll B\ll d$, $c\to0$ and $\lambda_d\to\lambda\in(0,\infty)$. Then
$$
 \boxed{\quad
 G=\begin{cases}
 \Theta(B/d),&\lambda<8/3,\\
 \exp[-\Theta(B)],&\lambda>8/3.
 \end{cases}\quad} \tag{1}
$$
Equivalently the crossover is $B/a=3/(16\log 2)$, about 0.2705 bits per unit of a. The bounds do not determine the boundary layer. The rates refer to improvement on the worst objective, not a probability that the algorithm happens to move.

## 1. A common error rule for a large menu

The upper bound on improvement for $\lambda>8/3$ is the main point. For one menu, the adversary could try to explain the data by an alternative objective minimized at zero. Here it must supply legal reports before knowing which menu entry will be used. The rule below depends only on the true objective and the current site. It permits a suitable alternative for every entry on a high probability event.

Let u be uniform on the unit sphere and take
$$
 Q(x)=\tfrac54\|x\|^2+\tfrac34(u^\top x)^2,\qquad
 f_u(x)=Q(x)-4u^\top x .
$$
The initial gap is 2 and the exact initial reading is zero. Fix small $\epsilon>0$ and $0<M<3/2$ close enough to $3/2$ that with $T=(1+\epsilon)t$,
$$
 4T^2/M<(\lambda-\epsilon)t^2 .
$$
This is possible since $4/(3/2)=8/3$. Let D be the odd function defined for $z\ge0$ by
$$
 D(z)=4T\min(z,4T/M)-(M/2)\min(z,4T/M)^2 .
$$
Thus $D(0)=0$, $D'(0)=4T$, $|D'|\le4T$, $\operatorname{Lip}(D')\le M$ and $|D|\le8T^2/M$. Choose a smooth cutoff $\chi:[0,\infty)\to[0,1]$ equal to one through 1 and zero from 2 on. For a sufficiently large fixed R report
$$
 Y(x)= f_u(x)+\tfrac12\chi(\|x\|/(RT))\,D(u^\top x/T). \tag{2}
$$
This rule is causal with absolute error at most $4T^2/M<\delta$ eventually. In particular it makes no reference to a future query.

## 2. What all the menus can see

Fix a tape and its at most $2^B$ lists, each including zero. For any small fixed $\xi>0$, with probability at least $1-e^{-\Omega(B)}$ over u, simultaneously for each list there is a decomposition
$$
 u=v+r,\qquad \|r\|\le T,\qquad
 |v^\top z|\le \xi T\|z\|
 \quad\text{on every chord of the list}. \tag{3}
$$
Indeed take a standard Gaussian g and normalize to u. For each fixed list the expected squared distance of g to the chord slabs of threshold $\xi T\sqrt d/2$ is $O(d e^{-\Omega_\xi(B)})=o(1)$ by the [chord bound](chords.md#1-the-short-proof). The same conclusion follows by bounding the probability of any violation over $O(d^2)$ chords and using the fourth moment of the norm. By Gaussian concentration of distance and a union bound over all lists, except with probability $e^{-\Omega(B)}$ the largest distance is at most $(1+\epsilon/3)t\sqrt d$. Divide by $\|g\|\ge(1-\epsilon/4)\sqrt d$ and take $\epsilon$ small. This proves (3), possibly with a different v and r for each list. In particular $|u^\top z|\le(1+\xi)T\|z\|$ on its chords.

## 3. Smooth compatibility with a stationary origin

Fix any such list. Put $P=I-uu^\top$. On $u^\perp$ prescribe the data
$$
 Px\ \mapsto\ -4(u^\top x-r^\top Px)
$$
at the sites. The data have Lipschitz constant $L_0\le 8[\xi+(1+\xi)T]T$ for large d. Indeed $\|Pz\|\ge\|z\|/2$, and $|u^\top z-r^\top Pz|\le |v^\top z|+\|r\||u^\top z|$. For $\nu=(3/2-M)/2$ apply [the smoothing lemma](safety.md#2-a-smooth-alternative-explanation-of-a-batch) to these values divided by $\nu$ and multiply back. Obtain a function H on $u^\perp$ with $\nu$-Lipschitz gradient, zero value and gradient at the origin, and errors on the data bounded by $10L_0^2/\nu$.

Use the alternative
$$
 \widetilde f(x)=Q(x)+H(Px)-4r^\top Px
       +\chi(\|Px\|/(RT))D(r^\top Px/T).
 \tag{4}
$$
Its gradient at zero vanishes by $D'(0)=4T$. In the transverse space the final term has gradient Lipschitz constant at most $M+C/R+C/(MR^2)$ by the product rule. The derivative of the radial cutoff is $O(1/(RT))$ and its Hessian norm is $O(1/(RT)^2)$ where nonconstant. Use the derivative and value bounds on D and $\|r\|\le T$. Choose R large enough that the last two error terms total at most $\nu$. The total perturbation to transverse curvature $5/2$ is at most $M+2\nu=3/2$. Curvature along u remains 4. Thus (4) belongs to the class and uniquely minimizes at zero.

On every listed site the last term of (4) differs from $\chi(\|x\|/(RT))D(u^\top x/T)$ by at most $O_{M,R}((\xi+T)T^2)$. To see this, if either cutoff is nonzero, $\|x\|\le4RT$ since zero is also listed. The arguments of D differ by at most $[\xi+(1+\xi)T]\|x\|$ by (3), and the cutoff arguments differ by at most $|u^\top x|/(RT)=O(T)$. Multiply by the derivative and supremum bounds. If neither cutoff is active there is no difference. Therefore
$$
 |\widetilde f(x)-Y(x)|
 \le 4T^2/M+10L_0^2/\nu+O_{M,R}((\xi+T)T^2)
 <\delta
$$
by choosing $\xi$ small after fixing $M,R,\epsilon$ and then taking d large. The half factor in (2) shares the required discrepancy between the true and alternative error intervals. The cutoff prevents large sites from resolving the difference between the two directional projections in D.

The alternative oracle clips (2) to its own admissible intervals, so the realized path and decision are identical. Per-run safety forces $X=0$. On the exceptional event any improvement is at most 2. Averaging over u and private tapes gives $G\le e^{-\Omega(B)}$. Conversely the [safe batch](safety.md) already offers $e^{-O(a)}=e^{-O(B)}$ here.

## 4. The other side of the threshold

For $\lambda<8/3$ the [menu bound](menus.md) gives $G=O(B/d)$ since $a\asymp B\gg\log d$. For a matching algorithm reserve two calls, estimate the projected negative gradient by the centered batch as before, then use a private spherical code to select a unit direction p. Take sites $\pm\gamma t p$ with $\gamma=8/3$. For large d these sites lie in the unit ball. Set
$$
 U=\frac{Y(\gamma t p)-Y(-\gamma t p)}{2\gamma t}+\frac34\gamma t+\frac{\delta}{\gamma t}.
$$
Taylor's inequality using curvatures 1 and 4 on the two halves gives $\nabla f(0)^\top p\le U$ on every run. Hence $X=p\min(1,(-U)_+/4)$ is safe and gives a decrease at least $\min(1,(-U)_+/4)^2\,2$.

It suffices to consider sequences with starting gap tending to 2. Then $g=-\nabla f(0)/4$ satisfies $\|g\|\to1$. The [ideal code](menus.md#1-a-safe-construction-using-one-adaptive-site) with $k-2$ first-round calls gives $g^\top p=(1+o_{\mathbb P}(1))t$. The selected direction is $o_{\mathbb P}(1)$ away from a marginally uniform unit direction. Indeed, conditional on the projected frame and first replies, replace its coordinate along the normalized estimate by an independent uniform-sphere coordinate and keep the residual unit direction. The old coordinate is $O_{\mathbb P}(t)$ and the new one $O_{\mathbb P}(d^{-1/2})$. The replacement is uniform in the measured subspace, hence marginally uniform in the ambient space.

The clean central slope differs from $\nabla f(0)^\top p$ by $o_{\mathbb P}(t)$. Subtract the affine and middle quadratic terms as in [the projection calculation](bounds.md#center-the-readings-to-cancel-a-common-unknown-offset). The normalized remainder on the sphere is $O(t)$-Lipschitz, so the replacement costs $o_{\mathbb P}(t)$ and spherical Poincaré gives a centered fluctuation of order $t/\sqrt d$ there. Opposite sites have the same marginal remainder mean. Thus
$$
 U/t\le -4+3\gamma/4+2\lambda/\gamma+o_{\mathbb P}(1)
       =-2+3\lambda/4+o_{\mathbb P}(1).
$$
The strict negativity gives improvement of order $t^2$ with probability tending to one. Safety covers the remaining runs. If the initial gap stays bounded away from 2 there is already a constant gain in the minimax comparison. This proves (1).
