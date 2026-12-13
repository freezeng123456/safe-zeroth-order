# A finite budget where feedback strictly helps on the full class

[Exact checker](finite_check.py) · [Output](finite.log) · [Multiplier calculation](extrapolate_check.py) · [Adaptive proof](extrapolate.md) · [Fixed-batch construction](batch.md)

In the [unit-ball problem](README.md) set
$$
 d=262144,\qquad k=d/2=131072,\qquad 0\le c\le10^{-8}.
$$
The error per reading, including the supplied origin reading, is at most $c/\sqrt d$. Then
$$
 \boxed{V_{\rm two\ batches}<1.0321<1.03588<V_{\rm one\ batch}.}
$$
This is a finite-dimensional minimax statement. The two infima range over arbitrary private algorithms in their respective information classes. The proof checks bounds analytically. It does not require sampling a frame this large or estimating rare event probabilities from runs.

## 1. Every nonadaptive design

Use the [orthonormal pair construction](batch.md#3-a-matching-hidden-direction) for $s=1/2$ at the fixed shift $\eta=1/64$. Thus
$$
 A=10/\sqrt{105},\quad B=1/\sqrt{21},\quad
 \lambda=2/3,\quad \mu=\sqrt5/3,\quad a=4/\sqrt{105}+\eta.
$$
As $v^\top u=25/(3\sqrt{105})>a$ this is admissible. For a fixed site of norm at most one, the probability that $v^\top x>\eta$ is at most $2\exp(-(d-1)\eta^2/2)$. To see this, represent v by a standard Gaussian divided by its norm. Condition on the other $d-1$ coordinates and apply the Gaussian tail bound to the first. The resulting expectation is bounded by $2(1-\eta^2)^{(d-1)/2}$. Simulating the linear transcript in [the batch proof](batch.md) therefore costs at most $8P_{\rm fail}$ in loss, with $P_{\rm fail}=2k\exp(-(d-1)\eta^2/2)$. No independence among the sites is needed.

Reveal the padded projection $Pe$ and condition also on the private tape. Given these data, $e-Pe$ has covariance equal to $(1-\|Pe\|^2)(I-P)/(d-k)$. Conditional on e, the other hidden unit vector is uniform in $e^\perp$. Thus the conditional means of u and v are $A Pe,\lambda Pe$, respectively, and the conditional variance of $v^\top x$ for any output based on these data is at most
$$
 \sigma^2=\lambda^2/(d-k)+\mu^2/(d-1).
$$
Upper bound the hidden correction by $\tfrac32(a-v^\top x)^2$ everywhere. With $r=\|Pe\|^2$ and $b=4A-3a\lambda>0$, minimizing the resulting quadratic over **all** x after the variance allowance gives a conditional lower bound
$$
 2-\tfrac32(a^2+\sigma^2) - b^2\frac{r}{8-6\lambda^2 r}.
$$
Here the quadratic part is $2\|x\|^2-\frac32\lambda^2(Pe\cdot x)^2$, positive definite. The variance allowance was first applied only to legal unit-ball outputs. Extending the quadratic minimization only lowers the result.

The projection fraction r has mean $1/2$ and variance $1/[2(d+2)]$. For $g(r)=r/(8-8r/3)$, $g(1/2)=3/40$ and $\max_{[0,1]}g''/2=9/64$. Hence replace the fraction by $3/40+9/[128(d+2)]$ and subtract $8P_{\rm fail}$ to obtain the claimed lower bound. The clean objective is drawn before the learner's seed and all reports can have zero error.


## 2. A specific two-batch policy

Use $d/4$ readings in each block of [the recursive algorithm](extrapolate.md). Center each block, giving rank $j=d/4-1$ in a space of dimension d, then $d-j$, respectively. Use radius $h=10^{-4}$ and cap the anchor and output at norm 0.96. Use the multipliers returned by **certified_block** at fractions $j/(d-j)$ and $j/d$ working backward from zero. Errors can see the query and full past. The fresh frame is independent of that past conditional on its subspace.

Consider first the unrestricted ideal trajectory using the projected gradients with no clipping. The recursion gives an expected gap below 1.030961. Its multipliers satisfy $1.21<\beta_1<1.212$ and $1.13<\beta_2<1.132$. Denote the projectors by P and Q. Put $y=\beta_1Pg$, $Z=\ker P$ and $v=\Pi_Z(u-R(y))$ as in [the interpolation argument](extrapolate.md). Impose the following events for squared projection fractions, treating zero vectors as automatic.

* P captures between 0.21 and 0.29 of u, and at most 0.29 of each of g and $\beta_1g-u$.
* Q captures at most 0.38 of v.

For Haar rank j in dimension N, the one-sided tail at deviation w from $p=j/N$ is at most $\exp(-Nw^2)$. Represent the fraction as $A/(A+B)$ for independent chi-squares of j and $N-j$ degrees. Apply the exponential moment bound to $(1-t)A-tB$ at $(t-p)/(2t(1-t))$ for a test fraction t on either side of p. The bound is $\exp[-N D_{\rm KL}(p\|t)/2]$ for the binary relative entropy, which is at least $2(p-t)^2$ by integrating the second derivative in p. All deviations above are at least 0.039. A conditional union bound gives failure probability at most $6\exp(-(d-j)0.039^2)$.

On these events $\|y\|^2\le0.29\beta_1^2$ and $\|\beta_1g-u\|\le0.70\|u\|$ by the integrated curvature interval. Since $y-u=P(\beta_1g-u)-(I-P)u$, its squared norm is at most $0.29(0.70)^2+0.79<1$. The curvature bound around y gives $\|v\|\le(5/8)\sqrt{.79}+3/8$. Thus both squared radii are bounded by
$$
 .29\beta_1^2+.38\beta_2^2(5\cdot .89/8+3/8)^2 < .96^2 .
$$

## 3. Value-only implementation

The actual method uses the same frames, generated block by block. The measured directions lie in Z, so all calls stay in the unit ball. The [centered error bound](bounds.md) at the actual anchor gives an RMS deviation from the current ideal projected negative gradient divided by four of at most
$$
 E=\frac{1.5(.58)h+c/(2h)}4
$$
in either block since $\sqrt{(d/4)/(d-j-1)}<.58$. On the good events the ideal states are feasible for the cap. Projection is nonexpansive and the negative gradient divided by four is 1-Lipschitz. The expected distance on good events, weighted by their probability, is consequently at most $[(1+\beta_2)\beta_1+\beta_2]E$. Use the unconditional RMS bounds on the errors to control this integral. No independence after restricting to good events is needed.

Multiply by 8 for the Lipschitz constant of the objective in the unit ball. On bad events add 8 times the failure probability since the unrestricted ideal gap is nonnegative. This gives an upper bound below 1.0321. The [checker](finite_check.py) rounds the relevant square roots outward, uses the first 101 nonnegative terms of the exponential series for reciprocal bounds, and verifies the final strict comparisons with exact fractions. Run **python finite_check.py** with assertions enabled.

## 4. More feedback at the same finite budget

At the same d and k, allow 186 nearly equal blocks. The [uniform growing-block bound](extrapolate-noise.md) gives a strict upper bound of 1.034 for every $0\le c\le10^{-5}$. This uses the cap 0.99 and block radii from that theorem. The [arithmetic check](finite_check.py) shows that the two terms inside the square are below 1.01218 and 0.00448 respectively. The fixed-batch lower bound is unchanged, since those instances use exact answers.

To obtain the parameters without allocating a random frame, import **plan** from [recursive.py](recursive.py) and call **plan(262144, 1e-8, finite_example=True)** for Section 2 or **plan(262144, 1e-5, blocks=186)** for Section 4. The dense reference solver is intended for smaller dimensions.
