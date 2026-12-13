# Why Cal stopped near the minimizer

**Every one of the 2,560 noisy near-start stalls was forced by the available information if safety is required for every admissible objective and error law.** The same 64 reports plus the initial zero admit a quadratic with unique minimizer zero. Any nonzero output raises that quadratic's value by at least half its squared norm. This applies to steps outside the pilot span too. There were no inconclusive rows.

This is a retrospective check of [Cal](../calibrate.py) under the [frozen protocol](../protocol.md). It covers dimension 128, radius .02, the five shapes, both noisy laws and 256 orientations each. The solver knows only the error bound $\delta=.02/\sqrt{128}$, including at the origin. A solver told the offset, the noise law, or that the minimizer has positive radius has extra information. The conclusion concerns uniformly safe output rules for these observations. A different query design, or one allowing some regression to lower average risk, is a separate problem.

## One explicit witness per tape

In the 63 untilted coordinates let $x_j$ be column $j$ of $hT$ for $1\le j\le 63$, with $h=.1$ and $T$ the positive tilt matrix used by Cal. Write $x_{64}=u$ for its paid trial. Include $(x_0,y_0)=(0,0)$. Choose $t$ at the midpoint of the intersection over $j=0,\ldots,64$ of

$$
 [y_j-2\|x_j\|^2-\delta,\ y_j-\|x_j\|^2/2+\delta].
$$

These intervals are necessary for a stationary quadratic. Their intersection alone does not prove a fit. Put
$$
 \lambda_j=\operatorname{clip}_{[1,4]} \frac{2(y_j-t)}{\|x_j\|^2},\qquad
 P=I-uu^\top/\|u\|^2,\qquad
 H=P\operatorname{diag}(\lambda_1,\ldots,\lambda_{63})P+\lambda_{64}(I-P).
$$

Extend $H$ by $2.5I$ on the orthogonal complement. The two projections are orthogonal, so $I\preceq H\preceq4I$ follows directly. The dependent trial gets its own curvature while the pilot retains individual adjustments in the orthogonal complement. Evaluate $q(x)=t+x^\top Hx/2$ at **every** site. Reject the certificate if any $|q(x_j)-y_j|>\delta$. This construction has no general guarantee of finding a fit when one exists.

[Exact checks](verify.log) gave minimum slack $4.47665815566\times10^{-6}$ at the 37th paid site of split, alternating errors, zero-based replicate 36. Minimum origin slack was $3.03732223862\times10^{-4}$. The per-tape file (archived path `margins.csv`) indexes the free origin by zero.

## Private frames and a fixed clean objective

Pointwise safety is immediate by replay. The following also handles **uniform safety in expectation**. Assume every fixed legal objective and every causal bounded-error oracle give $\mathbb E[f(X)-f(0)]\le0$. For any fixed task and law, the policy must return zero almost surely on the event that the observations admit a stationary quadratic fit with strict slack.

To prove it, approximate each strict witness by a rational symmetric Hessian and rational offset. First move the Hessian slightly toward $2.5I$ to ensure an interior spectrum. Finitely many strict inequalities survive. If the policy moved on a positive-probability subset, countability gives **one fixed quadratic** fitting a positive-probability subset of moving transcripts. On that quadratic let the oracle simulate the original task and causal law at observed queries, clipping each reply into the permitted interval about the quadratic. The initial report zero is legal. Coupling the private random draws, induction preserves every reply on that subset. Any move now incurs strictly positive regret relative to zero and no move can compensate elsewhere, contradicting the hypothesis. A randomized original error law can also be viewed as a mixture of deterministic causal laws.

For a prescribed stored report list and the same Cal query rule, an even simpler argument suffices. Choose a fixed frame and embed its strict witness in the ambient space. The oracle aims for those prescribed values in order, clipping as above. The allowed intervals contain the targets on an open neighborhood of that frame by continuity of the sites for fixed replies. This neighborhood has positive Haar probability. A deterministic output expressed in frame coordinates as a function of those replies therefore must equal zero on that list. For an arbitrary frame-dependent rule, the expectation statement holds almost surely and does not constrain exceptional individual seeds. None of these arguments selects the clean objective after seeing private random draws. The result gives no lower bound for unrestricted minimax gap from the empirical frequency of stalls.

## Reproduction and exact checks

From the workspace root run

    source work/env.sh
    export PYTHONPATH="$PWD/work/scipy_pkg"
    cd outputs/Ball/feedback_finite/price/line/near_fit
    "$PY" fit.py
    "$PY" verify.py

[Reconstruction](fit.py) verifies the frozen design, panel and seed hashes, advances the prescribed frame stream, checks the complete near noisy result arrays for bitwise equality with the archive, and extracts the paid replies via the original simulator. It stores witnesses (archived path `witnesses.npz`) as binary64 values for $y,t,\lambda,u$ and the shared pilot, with labels and floating residuals. The simulated objectives and orientations are used only to replay the experiment. The fit uses sites and replies.

[Verification](verify.py) computes feasibility separately. Each stored coefficient is converted exactly to an integer over $W=2^{80}$. For the integer vector $U=Wu$ and $Q=U^\top U$, the projection is $I-UU^\top/Q$. All errors are computed with denominator $2W^3Q^2$ and compared to $\lfloor W/\sqrt{320000}\rfloor/W$ using integer arithmetic. All 65 inequalities per row have slack greater than $4.4\times10^{-6}$. Floating conversions summarize the result.

This also certifies the supplied replies for ideal real Cal geometry. Write $A$ for the stored binary pilot and $A_*$ for the ideal one. They have the same two eigenspaces, the all-ones direction and its complement, with ideal squared eigenvalues $63/1000$ and $567/62000$. The verifier bounds squared eigenvalue errors by $10^{-16}$, so $\|A-A_*\|<10^{-15}$ and $\|A_*^{-1}\|<11$. It verifies $0<\|u\|<.2$ and
$$
 \left\|2A^\top u-(\mathbf 1/80-y_{1:63})\right\|_\infty<10^{-15}.
$$
The ideal uncapped trial solves this system with $A_*$ and zero residual. Its distance to $u$ is less than $11(\sqrt{63}+.4)10^{-15}/2<5\times10^{-14}$, so the unit cap is inactive. Keeping the exact stored quadratic, each ideal site's value changes by less than $10^{-13}$ since $\|H\|\le4$. The certificate is for replay of these binary reports, independently of roundoff in simulating the original nonlinear objectives.

The [preliminary diagonal search](explore.py) found 2,513 fits without the projection. Its other rows were inconclusive at that stage. The [construction check](simple.py) showed no iterative adjustment was needed. Neither exploratory script is required for the proof.
