# A confidence threshold without angular separation

[Information model](README.md) · [Separated lines](rays.md) · [Confidence rule](confidence.md)

The confidence threshold in [the line theorem](rays.md) still holds when distinct directions can approach one another arbitrarily closely. It suffices to control a fixed even moment of their inner products. The key is to interpolate on whole groups of nearby lines, where the required data come from a single linear functional.

## Statement

Take $k=\lfloor d/2\rfloor$, $\delta=c/\sqrt d$, $c\to0$ and $a=c\sqrt d\to\infty$. After the initial report zero, a private algorithm commits to a batch of at most $k$ queries in the unit ball. Discard zero sites and choose unit representatives $q_i$ of the distinct unoriented query lines. Any radii or repetitions on a line are allowed within the budget. For fixed $s\in\mathbb N$, $s\ge1$, and $M\ge1$, suppose each batch satisfies
$$
 \max_i \sum_j |q_i^\top q_j|^{2s}\le M. \tag{1}
$$
The empty batch qualifies. The output must satisfy $\Pr\{f(X)>f(0)\}\le p$ for every fixed admissible objective and causal error rule. Write $\ell=\log(1/p)$, including $\ell=\infty$ at $p=0$. The minimax worst expected gap over these algorithms satisfies
$$
 \boxed{\quad S_{s,M}\longrightarrow
 \begin{cases}
 1.04 & \ell=o(d/c^2),\\
 2 & \ell\gg d/c^2.
 \end{cases}\quad} \tag{2}
$$

A bounded frame operator implies (1) at $s=1$ by evaluation on $q_i$. The converse can fail. For example, take $k$ vectors $q_i=\sqrt{1-k^{-1/2}}\,e_i+k^{-1/4}e_0$ in an orthonormal coordinate system. Their squared inner products have row sums below two, while the frame operator has norm at least $\sqrt k$. The condition also allows pairs of arbitrarily close directions in mutually orthogonal planes. It excludes a growing number of nearly parallel distinct lines in one cluster.

The small-$\ell$ limit follows from the [unrestricted batch lower bound](batch.md) and the [orthogonal confidence rule](confidence.md), which satisfies (1) with $M=1$. Returning zero gives the upper bound 2. We prove the remaining lower bound below.

## 1. An interpolation lemma

There is a fixed odd degree $m$ depending only on $s,M$ with the following property. From any family satisfying (1) one can choose at most $k$ unit vectors $b_j$ such that, if $|b_j^\top v|\le B$ for all $j$, there is a symmetric order-$m$ tensor $T_v$ with
$$
 T_v[q_i,\ldots,q_i]=q_i^\top v,\qquad
 \max_i|q_i^\top v|\le C B,\qquad
 \|T_v\|_F\le C\sqrt k\,B,\qquad
 \|T_v\|_{\rm inj}\le C B . \tag{3}
$$
Here $C$ depends only on $s,M$. The injective norm maximizes the absolute contraction over independent unit vectors in all slots. All tensor spaces use the Frobenius inner product. The empty case uses $T_v=0$.

**Group the lines.** Let $L=\lceil 2^s M\rceil$, $\rho=\cos(\pi/(4L))$. Join two lines when $|q_i^\top q_j|>\rho$. Each connected component has at most $L$ lines. Otherwise take a connected subset of $L+1$ vertices. From any root the path lengths within the subset are at most $L$, so the unoriented angles from that root are at most $\pi/4$ by orienting consecutive vectors along each path. The root row in (1) would sum to at least $(L+1)2^{-s}>M$.

For a component $G$ write $U_G=\operatorname{span}\{q_i:i\in G\}$. Use as the $b_j$ the union, with multiplicities, of orthonormal bases of the $U_G$. The total dimension is at most the number of lines. Then $\|\Pi_{U_G}v\|\le\sqrt L B$. For $m=2N+1$ define
$$
 C_G=\operatorname{span}\{q_i^{\otimes m}:i\in G\}.
$$
The next estimate compares these subspaces without controlling any coefficient inside a nearly singular group.

**A trace bound.** On a symmetric tensor supported on an $r$-dimensional subspace, $1\le r\le L$, tracing out $2j$ slots in pairs costs at most $(1+j)^{L-1}$ in Frobenius norm. In fact it contracts those slots with the symmetrization of $I_r^{\otimes j}$, which equals
$$
 \frac{\mathbb E\,\omega^{\otimes 2j}}{\mathbb E\,\omega_1^{2j}},
 \qquad \omega\ \text{uniform on the unit sphere in that subspace}.
$$
The identity follows by testing against $x^{\otimes 2j}$ and using rotational invariance. The numerator has norm at most one. Dividing the $2j$-th moment of a standard Gaussian coordinate by that of the Gaussian radius gives
$$
 (\mathbb E\,\omega_1^{2j})^{-1}
 =\prod_{t=1}^j\left(1+\frac{r-1}{2t-1}\right)
 \le\prod_{t=1}^j(1+1/t)^{r-1}=(j+1)^{r-1}.
$$

**Cross terms.** Consider two groups of at most $L$ lines each, allowing the second to consist of an arbitrary single vector. Denote their representatives by $q_i,p_j$. Put $h_*=\max_{ij}|q_i^\top p_j|$. For unit Frobenius norm tensors $T=\sum_i u_i q_i^{\otimes m}$ and $S=\sum_j v_j p_j^{\otimes m}$, we claim that for $N\ge L^2$
$$
 |\langle T,S\rangle|\le P_L(N)\,h_*^{2(N-L^2+1)}, \tag{4}
$$
where $P_L$ is a fixed polynomial with positive coefficients. This bound is uniform in the coefficients of the two expansions.

Indeed, write $t_{ij}=q_i^\top p_j$ and $A_n=\sum_{ij}u_i v_j t_{ij}^{2n+1}$ for $n\ge0$. For $0\le n\le N$, this is the inner product of the two tensors after tracing $2(N-n)$ slots of each. Hence $|A_n|\le(1+N)^{2(L-1)}$. As a formal power series,
$$
 \sum_{n\ge0}A_n z^n=\sum_{ij}\frac{u_i v_j t_{ij}}{1-t_{ij}^2z}.
$$
With $D\le L^2$ pairs, the common denominator is $\prod_{ij}(1-t_{ij}^2z)$ and the numerator has degree at most $D-1$. Each numerator coefficient is bounded by $2^D(1+N)^{2(L-1)}$ by multiplying the first $D$ terms of the series by the denominator. The absolute coefficient of $z^n$ in the reciprocal denominator is at most $\binom{n+D-1}{D-1}h_*^{2n}$. Multiplying back and taking the coefficient at $N$ proves (4), since $A_N=\langle T,S\rangle$. Repeated inner products cause no difficulty.

**Interpolate the linear data.** For distinct components $G,H$ put $h_{GH}=\max_{i\in G,j\in H}|q_i^\top q_j|$. Then $h_{GH}\le\rho$ and $\sum_{H\ne G} h_{GH}^{2s}\le LM$. Choose $N$ large enough that $E=2(N-L^2+1)\ge4s$ and
$$
 P_L(N)\rho^{E-2s}LM\le1/2 .
$$
This is possible with fixed $s,M$. On the orthogonal direct sum of the abstract spaces $C_G$ define $A((T_G)_G)=\sum_G T_G$ in the ambient tensor space. The diagonal blocks of $A^*A$ are identities. By (4) the sums of the norms of the off-diagonal blocks in each row are at most $1/2$. Thus $(A^*A)^{-1}$ has norm at most two in the maximum of the block norms by the geometric series. Also $\|A((T_G))\|_F^2\le(3/2)\sum_G\|T_G\|_F^2$ by symmetry and $2xy\le x^2+y^2$.

On $C_G$ the functional $T\mapsto\langle v,\operatorname{Tr}^{N} T\rangle$ evaluates to $v^\top q_i$ on $q_i^{\otimes m}$. Its representing vector $R_G\in C_G$ has norm at most $(N+1)^{L-1}\sqrt L B$ by the trace bound. Take
$$
 (T_G)_G=(A^*A)^{-1}(R_G)_G,\qquad T_v=A((T_G)_G).
$$
Then $A^*T_v=(R_G)_G$, giving the interpolation and the Frobenius estimate in (3). In particular $\max_G\|T_G\|_F\le C B$.

For a unit vector $z$, the Gram matrix of the vectors $q_i^{\otimes 2s}$ has row sums bounded by $M$. Its operator norm is at most $M$, so
$$
 \sum_i |z^\top q_i|^{4s}\le M
$$
by applying the associated frame bound to $z^{\otimes 2s}$. Use (4) on each $T_G$ against $z^{\otimes m}$ and sum. Since $E\ge4s$, the sum of $\max_{i\in G}|z^\top q_i|^E$ over $G$ is at most $M$. Therefore $|T_v[z,\ldots,z]|\le C B$. The real polarization identity bounds the full injective norm by $m^m/m!$ times this diagonal supremum, by expanding the diagonal polynomial on signed sums of the $m$ unit inputs. This proves (3).

## 2. A fixed ensemble for the lower bound

Assume $\ell\gg d/c^2$. The following gives the probability argument in full to specify which choices are allowed to depend on the batch. Fix $0<\epsilon<1/2$, $\lambda=4-\epsilon$ and a unit vector $u$. Give exact reports on
$$
 Q(x)=\tfrac54\|x\|^2+\tfrac12(\lambda-5/2)(u^\top x)^2,\qquad
 f_u(x)=Q(x)-\lambda u^\top x.
$$
Its minimizer is $u$ and its starting gap is $\lambda/2$.

Choose $b\to\infty$ so slowly that $b^2/a\to0$ and $b^4d/c^2=o(\ell)$, omitting the second condition if $p=0$. Let $h=c/(32\sqrt L\, b)$ and $\tau=\sqrt c$. Independently of the learner draw an order-$m$ tensor $T$ with independent $N(0,\sigma^2/d)$ entries and $w\sim N(0,\tau^2 I_d/d)$ independently. The degree is fixed by the lemma. For a smooth cutoff $0\le\chi\le1$ zero up to $1/2$ and one from $1$ onward, define
$$
 P_T(x)=h\|x\|\chi(\|x\|/h)T[q,\ldots,q],\qquad q=x/\|x\|,\qquad P_T(0)=0.
$$
The alternative is $\widetilde f(x)=Q(x)+w^\top x+P_T(x)$. Its oracle clips $f_u(x)$ to $[\widetilde f(x)-\delta,\widetilde f(x)+\delta]$, a causal rule.

The Hessian norm of $P_T$ is bounded by $C_m\|T\|_{\rm inj}$. Differentiating $q$ once and twice costs $O(1/\|x\|)$ and $O(1/\|x\|^2)$ outside the zero region. The cutoff derivatives cost $O(1/h)$ and $O(1/h^2)$ only where $\|x\|\asymp h$. Thus $\|T\|_{\rm inj}\le t_0=\epsilon/(2C_m)$ gives curvature in $[1,4]$. The condition $\|w\|\le1$ puts the minimizer in the ball by strong convexity since the gradient at zero is $w$. Use $f_u$ and its exact reports for any invalid draw.

Take a sufficiently small fixed $\sigma>0$ to obtain $\Pr\{\|T\|_{\rm inj}\le t_0/2\}\ge3/4$. Indeed a $1/(2m)$-net of size at most $(1+4m)^d$ per slot costs a factor two in the norm by replacing one slot at a time. Each net contraction has variance $\sigma^2/d$, so a Gaussian tail union bound suffices. All distributional choices so far precede the private tape.

## 3. Matching a realized batch

Fix the batch. Use the component bases from Section 1 and take $v$ to be the projection of $u$ onto all the slabs $|b_j^\top v|\le b/\sqrt d$. These choices can be measurable by ordering lines by first occurrence, using Gram–Schmidt with zero residuals skipped and approximating the projection by strictly convex squared-penalty problems. In particular $|q_i^\top v|\le\sqrt L b/\sqrt d$.

When $\|u-v\|\le1/16$, use the following translation to lower bound mass in the fixed law,
$$
 T_0=-\lambda T_v/h,\qquad w_0=-\lambda(u-v).
$$
By (3), $\|T_0\|_{\rm inj}=O(b^2/a)=o(1)$ and $\|T_0\|_F^2=O(b^4/c^2)$. At each query $x$ the perturbation $P_{T_0}(x)$ equals $-\lambda v^\top x\,\chi(\|x\|/h)$ by oddness. The discrepancy from $f_u$ at the translated center is at most $\lambda h\sqrt L b/\sqrt d\le\delta/8$.

Before translation impose the symmetric convex restrictions
$$
 \|T\|_{\rm inj}\le t_0/2,\qquad \|w\|\le2\tau,\qquad
 |hT[q_i,\ldots,q_i]|\le\delta/4,\qquad |w^\top q_i|\le\delta/4 .
$$
The two norm bounds together cost at most a constant factor by independence and Markov's inequality. The [Gaussian slab inequality](chords.md) bounds the probability of this intersection from below by that constant times the product of the marginal slab probabilities. The tensor slabs have probabilities bounded below by a positive constant and each linear slab by a constant times $\sqrt c$. Thus the event has probability at least $\exp[-O(d\log(1/c))]$.

Translating the event by $(T_0,w_0)$ retains at least the fraction
$$
 \exp[-d\|T_0\|_F^2/(2\sigma^2)-d\|w_0\|^2/(2\tau^2)]
$$
of its probability, by pairing opposite points in the Gaussian density ratio and using $\cosh\ge1$. Every translated draw is valid for large $d$, has $\|\nabla\widetilde f(0)\|\le\lambda\|u-v\|+2\tau$, and matches the exact transcript because the total discrepancy at a site is at most $\delta/8+\delta/4+\delta/4$. Uniformly over the designated tapes this gives matching mass at least
$$
 r_d=\exp[-O(b^4d/c^2+d/c+d\log(1/c))],\qquad p/r_d\to0.
$$

## 4. From matching mass to expected loss

For each fixed $u$ the probability of worsening the starting point, integrated first over private tapes for each alternative and then over the alternative law, is at most $p$. Reverse the order. On any tape for which $\|u-v\|\le1/16$ and $\|X\|>2(\lambda\|u-v\|+2\tau)$ on the true experiment, all the matching alternatives have the same output and suffer a strict increase by strong convexity. The probability of those tapes is at most $p/r_d$.

Now average over $u$ uniform independently of the batch. Conditional on the batch, a standard Gaussian $g$ lies in the intersection of the at most $k$ slabs at threshold $b/2$ with probability at least $\Pr\{|N(0,1)|\le b/2\}^k=\exp[-o(d)]$. By the [Gaussian distance inequality](chords.md), the expected squared distance to that intersection is $o(d)$. Dividing a nearest point by $\|g\|$ gives a feasible vector for $u=g/\|g\|$ on $\|g\|\ge\sqrt d/2$, and zero is always feasible. Consequently $\mathbb E\|u-v\|^2=o(1)$. The tape bound and $\|X\|\le1$ give $\mathbb E\|X\|=o(1)$ on the true experiments. Their mean gap is at least $\lambda/2-\lambda\mathbb E\|X\|$. A worst fixed objective attains at least this lower bound in the supremum. Letting $\epsilon$ decrease to zero proves (2).
