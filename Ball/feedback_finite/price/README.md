# The cost of learning curvature in a finite budget

[Finite obstruction through 480,000](no_cross.md) · [Test of an implementable rule](line/README.md) · [Directional safeguard](line/rule.md) · [A separate safe separation at 128](../../stall/band.md)

Consider the [unit-ball game](../../README.md) with $d$ even, $k=d/2$ paid values and one free zero. This note gives a fixed family with a **common unit minimizer for every pair of curvatures at a given orientation**. The learner knows the family. It has two scalar parameters and one unknown unit vector. Even with noiseless data the best fixed batch cannot match a pilot and a single curvature reading. The difference here is in the *first correction* to the limiting risk.

Let $L=5/2$. In clean objective gap units, the minimax risks on this family satisfy
$$
 R_{\rm fixed}=\frac L4+\frac{17L}{32d}+o(d^{-1}),\qquad
 R_{\rm two}\le\frac L4+\frac{L}{2d}+o(d^{-1}).
$$
Thus one adaptive value saves at least $L/(32d)+o(d^{-1})$ in worst expected gap. In units of the cost of one lost direction near $LI$, the fixed batch pays $17/16$ and the two-batch rule pays at most $1$. The fixed result allows any rank, conditioning, randomization and final decoder. The lower bound compares the worst **absolute** risks. The adaptive rule needs no prior on either curvature. These asymptotics give no numerical separation at 128. The mechanism differs from [learning a hidden profile with a limiting benefit](../../ridge/criterion.md).

## One family for every dimension

Let $u$ be any unit vector, $s=u^\top x$, $\lambda,\beta\in[L-.005,L+.005]$. Write $T$ for the function $3t^2-2t^3$ on $[0,1]$, continued by zero on the left and one on the right. Define
$$
 \psi(s)=s^2 T((s-.2)/.15),\qquad \chi(s)=T((s-.65)/.35),
$$
$$
 D=\frac{\lambda\beta}{2(\lambda+\beta)}-\frac L4+(\lambda-L)^4+(\beta-L)^4,
 \quad f(x)=\frac\beta2\|x\|^2-\lambda s+
             \frac{\lambda-\beta}2\psi(s)+D\chi(s).
$$
The additive adjustment above .65 sets the limiting difficulty to be uniquely greatest at the interior point $(L,L)$. This is a designed statistical family. The adjustment is part of the objective even for the fixed-batch lower bound.

We have $f(0)=0$ and $\nabla f(u)=0$. Since $|T'|\le1.5$, $|T''|\le6$ almost everywhere, $|\psi''|<49$ and $|\chi''|<49$. By monotonicity of the harmonic mean, $|D|\le.005/4+2(.005)^4$. Consequently the Hessian lies between $I$ and $4I$ almost everywhere. The gradient is globally Lipschitz and $u$ is the unique minimizer. On parameter sets approaching $(L,L)$ the curvature is uniformly $L+o(1)$ in all directions.

For a fixed rank-$m$ plane with projector $P$, put $q=Pu$, $p=\|q\|^2$, and
$$
 K(p)=\beta+(\lambda-\beta)p,\qquad X_*(q)=\lambda q/K(p).
$$
For $.45\le p\le.55$ this point lies inside the ball with $u^\top X_*\in[.35,.65]$. Here the projected gradient vanishes and the gap is
$$
 Q(p)-D,\qquad Q(p)=\frac\lambda2-\frac{\lambda^2p}{2K(p)}.
$$
In particular $Q(1/2)-D=L/4-(\lambda-L)^4-(\beta-L)^4$. For the Haar projection at $m=k$ or $k-1$, $p$ is beta with parameters $m/2,(d-m)/2$. Its mean is $m/d$, its variance $2(m/d)(1-m/d)/(d+2)$. The probability of missing this central interval is exponentially small by the chi-square Chernoff bound. Bounded gap and bounded target norm make such tails negligible below. The absolute third centered moment is $O(d^{-3/2})$, by the second and fourth moments of the beta distribution.

## Two implementable rules

**Adaptive.** Sample $k-1$ orthogonal Haar directions $e_i$. Use radius $\eta=d^{-2}$ and set $Z=-\sum_i f(\eta e_i)e_i/\eta$. Put $v=Z/\|Z\|$ and spend the last call at $rv$, $r=1/\sqrt2$. Estimate
$$
 \widehat K=2\{f(rv)+r\|Z\|\}/r^2.
$$
Clip the estimate to $[1,4]$ and project $Z/\widehat K$ to the unit ball. On a zero norm, pad and return zero. On the central event $Z=\lambda q+O(d^{-3/2})$ and $u^\top rv$ is in the middle quadratic region. Thus the estimate equals the effective curvature $K(p)$ up to $O(d^{-3/2})$ uniformly. The gap differs from the span optimum by $o(d^{-1})$. For $m=k-1$, Taylor expansion gives
$$
 \mathbb E Q(p)-D=Q(1/2)-D+
 \frac{-Q'(1/2)+Q''(1/2)/4}{d}+o(d^{-1}).
$$
The coefficient is continuous and equals $L/2$ at $(L,L)$. The leading term has its unique maximum there. Compactness and the uniform expansion prove the claimed worst-case upper bound. One need not solve for the parameters separately.

**Fixed.** Use the same rank $k-1$ plane, query at radius .1 on every axis and also at .05 on the first one. The two radii determine $\beta$ exactly and all the values then give $Z=\lambda q$ exactly. Put $\widehat K=(\beta+\sqrt2\|Z\|)/2$ and project $Z/\widehat K$ to the ball. On the central event the additional gap relative to $X_*$ is
$$
 A(p)=\tfrac12 K(p)\lambda^2p\big(1/\widehat K-1/K(p)\big)^2.
$$
This function and its first derivative vanish at $1/2$. At equal curvatures $L$ its leading term is $L(p-1/2)^2/16$. Indeed $\widehat K-K=(L/2)(p-1/2)+O((p-1/2)^2)$ there. The extra mean cost is $L/(32d)$. Continuity and the same unique-maximum argument give the fixed upper bound.

## Fixed designs cannot recover the remaining information

Take $u$ uniform and independent of two curvatures with independent centered cosine-squared priors of width $h=d^{-1/3}$ around $L$ for sufficiently large $d$. Each density is $\cos^2(\pi(t-L)/(2h))/h$ on its interval. The shrinkage is chosen so $dh^4\to0$ and $dh^2\to\infty$. This prior fits the family eventually. The mean gap of the ideal rank-$k$ action is $L/4+o(d^{-1})$, since $\mathbb E p=1/2$, $Q''=O(h)$ and $D$ cancels the central value up to $O(h^4)$.

Condition on the learner's tape. For any fixed ball sites, except with probability at most $k\exp(-\Omega(d))$, every inner product with $u$ is at most .2. Couple the replies to the global surrogate $\beta\|x\|^2/2-\lambda u^\top x$ on every tape. The expected true gap changes by $o(1/d)$ for any decoder, including discontinuous ones, since the two transcripts agree outside that event and all ball losses are bounded. Extend the decoder by a ball-valued rule on any unanticipated input.

At full rank let $A$ be the matrix whose rows are the queries in an orthonormal basis of their span, $b_i=\|x_i\|^2/2$. Multiplying the surrogate replies by $-A^{-1}$ and rotating so $A^{-1}b=W e_k$ gives the equivalent observation
$$
 Y=\lambda q-\beta W e_k.
$$
For rank below $k$ grant $\beta$ and the exact first $k-1$ coordinates of $\lambda q$ in an enlarged plane. This simulates every surrogate reply. Add one final unmeasured axis to reach $k$. Conditional reflection of the complementary component of $u$ implies that projecting any answer to this $k$-plane cannot increase conditional expected loss, by convexity. Within the plane strong convexity gives a cost of at least $(L-o(1))\mathbb E\|\widehat X-X_*(q)\|^2/2$ above the ideal rank-$k$ gap, up to the exponentially small tails. This argument uses the actual function for scoring throughout.

### The two scores

Write $c=\beta/\lambda$, $J_p=p+c(1-p)$, $r=\|q_{1:k-1}\|$, $g=q_k$. Two orthogonal coordinates of the desired action are $(r,g)/J_p$. Their axes are known from $Y$ outside a null event. For $\theta=\log\lambda$ and $\rho=\log\beta$, differentiate the joint density of the observation and parameters at fixed $Y$. The likelihood is proportional to
$$
 \lambda^{-k}(1-p)_+^{(d-k-2)/2}.
$$
The score components are orthogonal in mean square. Their likelihood parts are respectively $-k+(d-k-2)p/(1-p)$ and $-(d-k-2)Wcg/(1-p)$, of vanishing inner product by oddness. Each has zero conditional mean at fixed parameters. The log-coordinate prior adds independent scores of information $J=O(h^{-2})=o(d)$. Beta moments give
$$
 I_\theta=\frac{2k(d-2)}{d-k-4}+J,\quad
 I_\rho=W^2\mathbb E[c^2]\frac{(d-k-2)(d-2)}{d-k-4}+J.
$$
For a bounded estimator, integration by parts at fixed observation identifies its error's inner products with the scores as the expectations of the target derivatives. The prior vanishes at its endpoints, and the likelihood has value and first derivative zero at the moving boundary for large $d$. No regularity of the estimator is required. Those two derivative columns are $(-a,0)$ and $(-b,Wl)$ with
$$
 a=\mathbb E\frac{rp(2c-1)}{J_p^2},\quad
 b=\mathbb E\frac{rc(1-p)}{J_p^2},\quad
 l=\mathbb E\frac{c(J_p-2(1-c)g^2)}{J_p^2}.
$$
Terms odd in $g$ integrate to zero. Thus $a,b\to1/(2\sqrt2)$ and $l\to1$. Projection of the two error coordinates onto the two orthogonal scores gives the uniform lower bound
$$
 \mathbb E\|\widehat X-X_*\|^2
 \ge a^2/I_\theta+(b^2+W^2 l^2)/I_\rho
 \ge (1/16+1-o(1))/d .
$$
The second ratio is bounded below by the smaller of its two endpoint values as a function of $W^2$. This is why arbitrarily ill-conditioned fixed probes are included.

On the deficient branch a hidden sign alone costs $\mathbb E[g^2/J_p^2]=(1+o(1))/d$ in squared error. For the transverse coordinate further grant $\lambda g$ as well as $\beta$. Its scale score still gives $a^2/I_\theta$ by the same argument with $\beta$ known. Add the two coordinate bounds. Averaging over private tapes gives the fixed lower bound as claimed.

[Independent score check](score_audit.md) · [Shape and upper check](shape_audit.md) · [Related unknown isotropic case](../spike_new.md). All comparisons are asymptotic and in exact arithmetic.
