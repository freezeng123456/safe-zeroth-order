# One round of feedback beats every private batch

[Exact batch limit](batch.md) · [Algorithm](split.py) · [Checks](split_check.py) · [Model](README.md)

**Theorem.** Let $k/d\to s\in(0,1)$, curvature lie in $[1,4]$, and the minimizer and queries lie in the unit ball. At zero error, and also for $c_d\to0$ with errors bounded by $c_d/\sqrt d$, two adaptive batches have a strictly smaller limiting upper bound on worst expected gap than the exact nonadaptive limit. At $s=1/2$,
$$
 \boxed{\quad
 \limsup V_{\rm two\ batches}\ \le\ \frac{27779296913}{26720000000}
   < 1.039645 < 1.04 =\lim V_{\rm one\ batch} .
 \quad} \tag{1}
$$
At this sampling fraction the strict separation persists for sufficiently small **fixed** positive c. The bound is on the worst-case mean. It does not predict that moving the second batch helps on each instance. The optimum with unrestricted feedback remains open.

## 1. Algorithm at half the dimension

Use the [notation](batch.md) $g=-\nabla f(0)/4$, $q=u-g$ and $R=-\nabla h/4$ with $h(x)=2\|x-u\|^2-f(x)$ after shifting the minimum to zero. Use the following fractions **of the dimension** and step multiplier
$$
 l=39/80,\qquad \epsilon=1/80,\qquad \beta=1.2005 .
$$

* Use about $ld$ random orthogonal columns at the origin. Center their value reports by subtracting the sample mean. Multiply by $-1/(4r)$ for probe radius r and synthesize the vector in those columns. Call the result G.
* Project $\beta G$ to the ball of radius 0.86 to get y. Draw about $\epsilon d$ **fresh** orthogonal columns inside the orthogonal complement of the pilot's centered span. Make the second batch of calls at y plus r times each fresh column. Form a centered estimate of $-\nabla f(y)/4$ in these columns as before.
* Clip this last estimate to length at most $\sqrt{1-\|y\|^2}$ and add it to y.

Use exactly k sites in total. Round the second block to the nearest integer and give the rest to the pilot. Each block loses one direction to centering. No extra reading is needed at y. For very small budgets where a block has fewer than two directions the theorem is not a finite-dimensional recommendation.

## 2. Analyze the two steps

We clip **only the fresh displacement** to length $\sqrt{1-\|y\|^2}$ in the last step, leaving y unchanged. The unperturbed step fits with probability tending to one. Choose a pilot cap $r_0<1$, write $l=s-\epsilon$, and require
$$
 r_0>\sqrt l,\qquad
 r_0^2+4\epsilon/(1-l)<1 .
$$
Both inequalities hold for the stated example. For the general theorem take $r_0=(1+\sqrt s)/2$ and $\epsilon>0$ small enough.

First analyze ideal gradients. Let P project onto the first centered span and Q onto the second. These have limiting rank fractions l and $\epsilon$. Conditional on the first transcript and frame, Q is uniform in $P^\perp$. Let $y_0$ be the projection of $\beta Pg$ onto the radius-$r_0$ ball. For any y in the pilot span with that radius bound,
$$
 -Q\nabla f(y)/4=Q(u-R(y)).
$$
Its squared norm has conditional mean $\rho_d\|(I-P)(u-R(y))\|^2$ where $\rho_d=\operatorname{rank}(Q)/(d-\operatorname{rank}(P))\to\rho=\epsilon/(1-l)$. Because $\|\nabla f(y)/4\|\le 1+r_0<2$, the ideal step fits in the allowed ball with probability $1-o(1)$ uniformly. Indeed the projected fraction of squared norm of any fixed vector in an N-dimensional space has variance $2j(N-j)/[N^2(N+2)]$ at Haar rank j, by the sphere fourth moments. The same estimate gives $\|Pw\|\le r_0$ with probability $1-o(1)$ for $w=u-tq$.

Smoothness of f gives improvement in **half the gap** at least $\|Q(u-R(y))\|^2$ for the ideal second step. Combine it with the last square of [the interpolation inequality](batch.md#1-an-inequality-that-keeps-the-change-of-curvature) by completing squares,
$$
 \tfrac43\|R(y)-tq\|^2+\rho\|(I-P)(u-R(y))\|^2
 \ge \frac{\rho}{1+3\rho/4}\|(I-P)w\|^2 .
$$
Crucially this estimate does not depend on y. For the remaining terms with $y=y_0$, the projection can only reduce $\|y_0-Pw\|^2$ when $\|Pw\|\le r_0$. All exceptional terms are uniformly bounded. Taking expectations and setting
$$
 a=\frac{\epsilon}{1+3\epsilon/[4(1-l)]}
$$
gives the upper bound
$$
 \begin{aligned}
 \tfrac12\mathbb E f(X)
 &\le \|u\|^2-C_t\|q\|^2+
 l[\beta^2\|g\|^2-2\beta w^\top g]-a\|w\|^2+o(1)\\
 &= A\|u\|^2+2B u^\top q+D\|q\|^2+o(1),\\
 A&=1+l(\beta^2-2\beta)-a,\\
 B&=l\beta(1+t-\beta)+at,\\
 D&=-C_t+l(\beta^2-2\beta t)-at^2 .
 \end{aligned} \tag{2}
$$
At half budget use $t=0.19638$ in the proof. The exact coefficients are
$$
 2A=27779296913/26720000000,\quad
 B=-368439/668000000000,\quad D=-283170249/33400000000000 .
$$
As $u^\top q\ge0$ by $\|g\|\le\|u\|$, this proves (1) for ideal projections.

## 3. The entire range of sampling fractions

At $\epsilon=0$ take $t_0=\theta$ from [the batch curve](batch.md), $\beta_0=1+t_0$. Perturb these parameters linearly with slopes
$$
 \beta'=\frac{t_0^2}{2s(1-t_0+t_0^2)},\qquad
 t'=\beta'-\frac{t_0}{s\beta_0}.
$$
Using $l=s-\epsilon$ and $a'(0)=1$, differentiation of (2) gives
$$
 B(0)=D(0)=B'(0)=D'(0)=0,\qquad
 A'(0)=-\frac{t_0^2(1-t_0)^2}{1-t_0+t_0^2}<0 .
$$
One can verify this by substituting $s=4t_0(2-t_0)/[3(1-t_0^2)]$. Since $\|q\|\le2\|u\|$, the linear improvement dominates the uniform quadratic residual for sufficiently small fixed $\epsilon$. Thus the separation holds for every $0<s<1$. This is a claim about minimax values. On a given function moving the second batch can help, hurt or leave the gap unchanged.

## 4. Realizing the projections with values and causal errors

For positive c take $r=\sqrt{2c/3}$ small enough that $r^2+r_0^2\le1$. For zero error use $r=1/d$, reduced if needed for feasibility. The [centered estimate](bounds.md) works in any subspace through the chosen base point. Its proof uses only a curvature bound on that subspace, so it also applies conditionally on the pilot transcript for the fresh frame. When estimating the **negative gradient divided by four**, the root mean squared perturbations in the pilot point and the fresh displacement have upper bounds
$$
 E_1=\beta\sqrt{6lc}/4+o(1),\qquad
 E_2=\sqrt{6\rho c}/4+o(1).
$$
For the second estimate $\delta=c/\sqrt d$ uses the original dimension. Bounding its noise term with the smaller complement dimension only enlarges the estimate. Projection onto the pilot ball is nonexpansive. Generate the fresh directions after choosing y, independently of the past. No independence between site errors is assumed.

In (2) the fresh stage is evaluated at the **actual** y. For displacement v its contribution to the smooth upper bound on the half gap is $-\|v_*\|^2+\|v-v_*\|^2$ with $v_*=-Q\nabla f(y)/4$. When the ideal displacement fits, clipping the estimate to the feasible displacement ball only reduces its squared error. Otherwise both clipped displacement and ideal displacement have bounded norm, so the added price is at most $E_2^2+o(1)$. The completion of squares remains valid for this y.

The only other change is in the quadratic $\|y-Pw\|^2$. Its increase in expectation is at most $2E_1\sqrt l\,J+E_1^2+o(1)$, where
$$
 J=\max(|\beta-1|,|\beta-1-\tfrac34(\beta-t)|).
$$
Indeed $\|y_0-Pw\|\le\|P(\beta g-w)\|$ except on the vanishing event above. Also $q=Mu$ for a symmetric matrix $0\preceq M\preceq3I/4$ by the integrated curvature bounds, so $\|\beta g-w\|\le J$. For a merely Lipschitz gradient, mollify f, apply the matrix representation to the gradient difference between 0 and u, and take a convergent subsequence of the bounded matrices. Apply Cauchy–Schwarz to the cross term.

This proves the theorem for $c_d\to0$. At half budget and fixed $0<c\le10^{-7}$, adding $2(2E_1\sqrt l J+E_1^2+E_2^2)$ to (1) still gives less than 1.04. The one-batch lower example remains valid with zero errors. The positive noise range is a conservative sufficient condition. The proof gives no numerical crossover dimension.
