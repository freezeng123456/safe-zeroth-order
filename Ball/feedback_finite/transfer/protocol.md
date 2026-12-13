# Predicting transfer of the revised first displacement

This is a new test of the [norm-based two-batch rule](../pilot_gain.md). Hash this file and the forecast script before the shape designer receives its assignment. The plan and predictions are separate from the earlier [held-out study](../../crossover/README.md).

## Methods

Pay $k=d/2$ with supplied zero at zero at $d=64,128,192,200,256,512,1024$. Use common Haar coordinates. Put $m=d/4$, $\alpha=1.141,\ b(Y)=1.404-1.284\|Y\|^2,\ c_2=1.156$. Estimate $Y=-P\nabla f(0)/4$ with $m$ readings and $W_z=-Q\nabla f(z)/4$ with the other $m$. The fresh block is a centered frame on $m-1$ directions at $z=\alpha Y$. Return $\Pi_{.99}(b(Y)Y+c_2W_z)$, returning zero on an infeasible first anchor as in the proof. This method is named Rev.

- Full uses a fixed batch of all k directions and coefficient 1.2. Include an alternative fixed step 1.4.
- Match uses the same two frame blocks as Rev, both from zero with 1.2. It matches Rev in rank and would use k−1 independent forward probes at infinitesimal radii.
- Frozen uses the same blocks and $c_2$ as Rev, with 1.2 on Y at output. The anchor is $\alpha Y$.
- Still uses the same coefficients as Rev and the same sites as Match. Rev minus Still isolates the shift.
- Include the previous recursive two-block clean schedule (1.211199, 1.131483) at the same rank and the protected revision below. Include a four-batch control using the new [four multipliers](../four.md), one full pilot followed by three centered blocks of size d/8, rank $k-3$. For d=200 the sizes are all 25. This is a transfer of steps, not a finite certificate at those dimensions.

Project every final point to radius .99. At exact values use forward pilot radius $10^{-6}$ with a $5/4$ curvature subtraction, fresh blocks use radius $10^{-6}$ with mean subtraction. Use m orthonormal directions per block. At $c=.02$ use radius .1 and a tilted first frame as in noise.md with squared common component $\max(.1,1/b)$ for b probe sites. Subsequent frames remain orthonormal and centered. The fixed full rule uses one such tilted frame. Use alternating errors $\delta(-1)^{j-1}$ on paid index j with $f(0)=0$. Study an additional adverse law at 128 with $f(0)=\delta$ and added error $-\delta\operatorname{sign}(f(x)-f(0)-1.25\|x\|^2)$. The true function is fixed before all frame draws.

Protect Rev by testing the two-term descent inequality from the proof below. If that fails use the first block with [simplex recovery](../../simplex/step.md), up to 12 dual updates for d=128, otherwise only the inexpensive candidate and initial spectral check. At both noise levels report how often this recovers a decrease. Include a zero-on-rejection guard control. No extra calls. For near starts at d=128 also compare an orthogonal pilot in the protected rule under .02.

## Forecast and adversarial checks

An isotropic quadratic with curvature 4 should show improvement of Rev over Full near 128 and a clear benefit over Frozen. With small gradients at curvature 4 the larger first displacement should hurt. At curvature 1 with boundary optimum the larger first displacement should help Frozen but may fail against Full when directions are scarce. The file scalar.csv will give the quantitative predictions before any new shapes. A nominal age of 200 is where two upper bounds cross, and should not predict a common observed crossover.

Use fresh low-rank anisotropic quadratics and nonquadratic convex families with boundary and near starts, selected independently of the predictions. Freeze a mean-projection prediction of Rev minus Full and Rev minus Frozen on each boundary shape before drawing tapes. Expect the advantage over Frozen when the unconstrained update along Y favors the norm revision. There should be both signs across the new shapes. Specific accuracy criterion is at least 75% correct signs in exact-data cells where the forecast magnitude exceeds .001. Otherwise the mean approximation fails this test. Compare ranks and movement separately. No sign criterion on noisier cases. Include COBYQA as an external point of reference at 128 on a smaller subset where available, counting actual paid calls and obeying site constraints. Report if full budgets are unused.

Use 1,024 paired draws at 128 and 512 per other dimension for boundary cases. Use 256 paired draws per near family at 128. Store original paired gaps, changes from the start, 95th percentile and largest disadvantage to Full, standard errors of differences, rejection rates and regression rates. Report adverse outcomes. No claim of uniform domination follows.

## Protecting the output

Let $E_0,E_1$ be the deterministic errors on $Y,W_z$ from [the guard proof](../reserve.md), using the actual radii, frame inverse norms, and initial offset allowance. For $b=b(Y)$ and an unclipped feasible candidate $X=bY+c_2W_z$, use
$$
D=-2b(2-b)\|Y\|^2+4|b|E_0\|Y\|-2c_2(2-c_2)\|W_z\|^2+
4c_2(E_1+.375|b-\alpha|\|Y\|)\|W_z\|.
$$
Accept if $D\le0$, the anchor is legal, and $\|X\|\le.99$. Indeed expand at zero to bound $f(bY)$ and then expand at $bY$ along $c_2W_z$. Projecting onto the fresh directions kills the identity component of the Hessian, so the difference between their gradients at $bY$ and $\alpha Y$ has norm at most $1.5|b-\alpha|\|Y\|$. The bound follows also by Lipschitz continuity of the gradient of $f-1.25\|\cdot\|^2$. On any rejection use the specified fallback. A positive certificate is an upper bound on the possible increase. It need not mean the candidate actually regressed.
