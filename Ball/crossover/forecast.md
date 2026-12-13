# Predicting gains on a specified objective

Throughout, a contrast is the first method's clean gap minus the second method's. Negative favors the first. At $k=\lfloor d/2\rfloor$ the earlier limiting worst-case comparison predicts a small advantage of several batches. Its signs do not transfer to every instance. For example the [finite negative result](../spike_negative.md) gives an increasing objective from moving otherwise identical probes, even at positive finite radii. See [Haar calculations](../finite_moments.md) for quadratics and the [diagnosis](diagnosis.md) for the previous trials.

## A finite-dimensional recursion

Suppose $f(x)=F(R,w)+\text{constant}$, $R=\|x\|^2$, $w=S^\top x$, where S has q orthonormal columns. The solver sees neither S nor F. Let $P_i$ be the centered projector of block i, with rank $r_i$. These projectors are mutually orthogonal. Set $p_i=r_i/d$ and $M_i=S^\top P_i S$. At the current iterate Z, $\nabla f=2F_R Z+S F_w$. Every next projector kills Z. For step $t_i=\beta_i/4$, define $g=-F_w$ at whichever center is probed. In the derivative limit the exact recursion before clipping is

$$
 w\gets w+t_i M_i g,\qquad R\gets R+t_i^2 g^\top M_i g .
$$

Clipping scales w by the radial factor and R by its square. When q is one, $M_i$ are Dirichlet components with parameters $r_i/2$ and leftover $(d-\sum r_i)/2$. On a quadratic with curvature $\lambda$ along the minimizing axis and m transversally, $g=\lambda \|u\|+(m-\lambda)w$. Each shift thus multiplies the remaining signal by $1+(m-\lambda)t_i M_i$. A shift shrinks future steps exactly when the signal direction is stiffer than the other directions. Understepping can then get worse.

This formula predicts a crossover from the expected decrease and the sacrificed ranks. With a single axis and two blocks one can integrate the polynomial exactly when uncapped. For $m=4,\lambda=1,\|u\|=1$ the two-batch contrast changes from about $+8.63\,10^{-6}$ at d=134 to $-4.19\,10^{-5}$ at d=136. At d=128 the full two-batch change is $+.0000932$ although moving alone contributes $-.0030442$. For $m=\lambda=4$, $\|u\|=.75$, the change crosses between 184 and 186, entirely due to the schedule. These are predictions on fixed instances with noiseless readings. They are separate from the comparison between suprema.

## From a noisy block to a response formula

For bounded error use the specific reactive test law, with current error $+\delta$ if the clean value fell or stayed the same and $-\delta$ otherwise. This section predicts its typical response. Fix q and the number of blocks, each with positive limiting rank fraction. For a raw orthogonal probe v at center Z, $v^\top Z=0$. At radius h use $g=-F_w(\|Z\|^2+h^2,S^\top Z)$, accounting for the radial change. With $s_i=\sqrt d S^\top v_i$ and $B=c/h$, the negative scaled centered response has leading variable

$$
 L_i=g^\top s_i-B\,{\rm sign}\{g^\top(s_i-s_{i-1})\}.
$$

The indices here run within a block. The first comparison with the preceding block is exceptional. The Gaussian limit for consecutive s gives
$$
 E(s_i L_i)=\alpha g,\quad
 \alpha=1-\frac{B}{\sqrt\pi\|g\|},\qquad
 E L_i^2=\|\alpha g\|^2+B^2(1-1/\pi).
$$
Indeed, $s_i$ regressed on the scalar difference has coefficient $g/(2\|g\|^2)$ and the expected absolute difference is $2\|g\|/\sqrt\pi$.

For smooth fixed F and nonzero limiting g, these moments give the large-d block update. Conditional on the past the remaining restriction of S has Gram matrix $I-\sum_{l<i}M_l$. It concentrates at $(1-\sum_{l<i}p_l)I$. A fresh Haar frame restricted to this fixed number of columns can be represented by normalized Gaussian rows, with the normalizing matrix converging to identity after scaling. Empirical moments of adjacent pairs converge by splitting into disjoint even and odd pairs. A vanishing perturbation changes signs only near a scalar Gaussian tie, whose probability tends to zero. Taylor errors for the feature perturbation after rescaling vanish in mean square for bounded second derivatives. Block centering removes a sample average tending to zero. Induction works while these hypotheses persist along the limiting path.

## Finite prediction used before evaluation

For each block [forecast.py](forecast.py) replaces g by $\alpha g$ in the first recursion and adds $t_i^2p_i B^2(1-1/\pi)$ to R. It then uses second-order propagation around $M_i=p_i I$, with exact covariance
$$
 {\rm Cov}((M_i)_{ab},(M_j)_{ce})=
 \frac{d(p_i 1_{i=j}-p_i p_j)}{(d+2)(d-1)}
 \left(1_{a=c,b=e}+1_{a=e,b=c}-\frac2d1_{a=b,c=e}\right).
$$
Rotation invariance and the fixed trace determine the tensor up to scale. A diagonal entry is a sum of squared spherical coordinates, with variance $2p_i(1-p_i)/(d+2)$. Different block entries have the corresponding Dirichlet covariance. The evaluator uses symmetric second differences at .03 times each covariance square-root column. It also saves the simpler mean substitution.

This finite correction is **an approximation**. It omits the covariance of the residual noise with the frame, block-boundary errors, finite-radius feature curvature, clipping transitions and higher moments. It can fail for small signal or a branch near a decision threshold. For Reflect it uses the mean bulk curvature to choose the sign. For Ray it assumes the first check improves on the previous probe, simulates the second comparison on the predicted geometry, and averages the two initial offsets. These are forecasts of expected gaps. The evaluation uses all actual responses, with no access to the forecast or shape descriptors.

The base geometry is related to [Kozak et al.](https://arxiv.org/abs/2107.03941) on orthogonal differences. The calculation here tracks disjoint centered spans across a fixed number of stages and a specific reactive error law. The directional check also relates to [Berahas, Byrd and Nocedal](https://optimization-online.org/wp-content/uploads/2018/03/6543.pdf) on finite differences and noise-aware line search. No priority claim is made.
