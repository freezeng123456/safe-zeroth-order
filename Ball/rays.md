# Confidence limits for direction sets with bounded overlap

[Information model](README.md) · [Probability guarantee](confidence.md) · [Every-run guarantee](safety.md)

Let $k=\lfloor d/2\rfloor$, $a=c\sqrt d\to\infty$, $c\to0$, $\delta=c/\sqrt d$. Given a permitted failure probability $p$, write $\ell=\log(1/p)$. Consider all private one-batch designs, possibly with several radii on each line, that obey the following conditions with fixed constants $M\ge1$, $0\le\rho<1$. For the distinct unoriented query lines choose arbitrary unit representatives $q_i$. Require
$$
 \left\|\sum_i q_iq_i^\top\right\|_{\rm op}\le M,\qquad
 |q_i^\top q_j|\le\rho\quad(i\ne j).
$$
The conditions are per realized batch. They allow orthogonal lines, antipodal pairs, radial repeats, regular simplices in growing dimension and some overcomplete frames. No independence between the radii, directions or other private decisions is needed.

Among all such designs satisfying $\Pr(f(X)>f(0))\le p$ for each admissible objective and oracle, the minimax worst expected gap satisfies
$$
 \boxed{\quad S_{\rm lines}\longrightarrow
 \begin{cases}
 1.04 & \ell=o(d/c^2),\\
 2 & \ell\gg d/c^2 .
 \end{cases}\quad} \tag{1}
$$
The first limit is the [confidence rule](confidence.md) and [unrestricted batch lower bound](batch.md). We prove the second one. In particular, taking several values per line to cancel quadratic bias does not avoid the transition. The proof constructs a distribution of smooth functions **independent** of the realized batch. It does not use the assumption that a probability-zero realization must be safe.

## 1. A hard quadratic and a random perturbation

Fix $0<\epsilon<1/2$, $\lambda=4-\epsilon$, $u$ a unit vector. Use the true function
$$
 f_u(x)=Q(x)-\lambda u^\top x,\qquad
 Q(x)=\tfrac54\|x\|^2+\tfrac12(\lambda-5/2)(u^\top x)^2.
$$
Give exact reports. The starting gap is $\lambda/2$. Consider the following alternative ensemble for this fixed u.

Take an odd integer $m\ge3$ with $M\rho^{m-2}\le1/2$. Let T be an order m tensor with independent $N(0,\sigma^2/d)$ entries (all ordered indices), and w an independent $N(0,\tau^2 I_d/d)$ vector. For $h>0$ let
$$
 P_T(x)=h\,r\,\chi(r/h)\,T[q,\ldots,q],
 \qquad r=\|x\|,\quad q=x/r ,
$$
with zero value at the origin. Choose a smooth cutoff $0\le\chi\le1$ equal to zero on $[0,1/2]$ and one on $[1,\infty)$. Use
$$
 \widetilde f(x)=Q(x)+w^\top x+P_T(x).
$$
The Hessian norm of $P_T$ is at most $C_m\|T\|_{\rm inj}$, where the tensor norm is the supremum over unit vectors in every slot. Indeed away from the cutoff the second derivative of $r T[q,\ldots,q]$ has norm $O_m(\|T\|_{\rm inj}/r)$, from differentiating $x/r$. On the transition annulus $r\asymp h$ the first two derivatives of the cutoff cost at most $C/h,C/h^2$. Thus take $\|T\|_{\rm inj}\le t_0=\epsilon/(2C_m)$ and $\|w\|\le1$ for validity, using the original objective for any invalid draw. Strong convexity puts the alternative minimizer within $\|w\|$ of zero. The reports under this alternative are the exact $f_u(x)$ clipped to the allowed interval. This is causal and gives zero at the origin.

Choose $\sigma>0$ a sufficiently small fixed constant depending on m and $\epsilon$ that $\Pr(\|T\|_{\rm inj}\le t_0/2)\ge3/4$. To see this, take a $1/(2m)$-net of the unit sphere with at most $(1+4m)^d$ points in each slot. The norm is at most twice the maximum over the product net by a telescoping replacement. Each contraction is Gaussian of variance $\sigma^2/d$, so the union bound suffices. Set $\tau=\sqrt c$.

Choose $b\to\infty$ sufficiently slowly that $b^2/a\to0$ and $b^4d/c^2=o(\ell)$. Take $h=c/(32 b)$. All of these choices precede the learner's tape.

## 2. How much probability can match a given batch?

Now fix the batch and consider a vector v satisfying $|q_i^\top v|\le b/\sqrt d$ for all lines, $\|u-v\|\le1/16$. The next few quantities witness mass in the fixed ensemble. None changes the sampling law. Take
$$
 w_0=-\lambda(u-v),\qquad
 T_0=\sum_j z_j q_j^{\otimes m},\qquad
 \sum_j(q_i^\top q_j)^m z_j=-\lambda q_i^\top v/h .
$$
The coefficient matrix has unit diagonal and each absolute off-diagonal row sum is at most $\rho^{m-2}\sum_{j\ne i}(q_i^\top q_j)^2\le1/2$. Thus $\|z\|_\infty\le 2\lambda b/(h\sqrt d)=O(b^2/a)$. This gives
$$
 \|T_0\|_F^2\le\tfrac32\sum z_j^2=O(b^4/c^2),
 \qquad \|T_0\|_{\rm inj}\le M\|z\|_\infty=o(1).
$$
For the latter bound use Cauchy–Schwarz on the first two slots and bound the other inner products by one. At each site on the line, either orientation, $P_{T_0}(x)=-\lambda v^\top x\,\chi(r/h)$ by oddness. The mismatch against $f_u$ when using $T_0,w_0$ is at most $\lambda h b/\sqrt d\le\delta/8$, including sites closer than h.

For the unshifted Gaussian draws impose the symmetric convex restrictions
$$
 \|T\|_{\rm inj}\le t_0/2,\qquad \|w\|\le2\tau,\qquad
 |w^\top q_i|\le\delta/4,\qquad
 |hT[q_i,\ldots,q_i]|\le\delta/4 .
$$
The two norm restrictions together have probability bounded below by a constant by independence and Markov's inequality. Successive application of the [Gaussian slab inequality](chords.md) to the remaining constraints gives probability at least $\exp[-O(d\log(1/c))]$. Indeed each linear slab has marginal probability at least a constant times $\min(1,c/\tau)$, and each tensor slab at least a constant times $\min(1,c/(\sigma h))$.

Translate this symmetric event by $(T_0,w_0)$. Its probability decreases by a factor no worse than
$$
 \exp[-d\|T_0\|_F^2/(2\sigma^2)-d\|w_0\|^2/(2\tau^2)]
$$
by pairing Gaussian density ratios at opposite points and using $\cosh\ge1$. Hence uniformly over the stated tapes the original ensemble puts probability at least
$$
 r_d=\exp[-O(b^4 d/c^2+d/c+d\log(1/c))]=\exp[-o(\ell)]
$$
on valid alternatives with the exact same transcript and $\|\nabla\widetilde f(0)\|\le\lambda\|u-v\|+2\tau$. The clipping in the oracle is inactive on these tapes, since the total discrepancy is bounded by $\delta/8+\delta/4+\delta/4$.

## 3. From probability to loss

For each fixed u integrate the probability of a worsening step, first over the private tape for each fixed alternative and then over the ensemble. The result is at most p by hypothesis. Reverse the order of integration. Whenever $\|u-v\|\le1/16$ and
$$
 \|X\|>2(\lambda\|u-v\|+2\tau),
$$
all matching alternatives above would suffer a strict increase by strong convexity, so the probability of such tapes is at most $p/r_d=o(1)$. One can take v to be the projection of u onto the simultaneous slabs in Section 2. It depends measurably on the batch, for example by approximating the projection with strictly convex squared-penalty problems.

Finally average over u uniform independently of the batch. The mean squared distance to the slabs tends to zero. In fact, for a standard Gaussian g the intersection at threshold $b/2$ has probability at least $\Pr(|N(0,1)|\le b/2)^k=\exp[-o(d)]$ by the slab inequality. The [Gaussian distance bound](chords.md) and normalization on $\|g\|\ge\sqrt d/2$ give the assertion for $u=g/\|g\|$. Consequently $\mathbb E\|X\|=o(1)$ on the original quadratic experiments. Their mean gap is at least $\lambda/2-\lambda\mathbb E\|X\|$. Letting $\epsilon$ decrease to zero proves (1).

The [bounded moment extension](overlap.md) removes the pairwise separation condition. The comparison does not fix the value when $\ell$ is a positive constant times $d/c^2$. It also leaves open the exact transition for batches containing many nearly coincident lines. The [general lower bound](rare.md) handles these with a logarithmic loss.
