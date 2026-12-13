# Held-out half-budget transfer test

At $d=128$, $k=64$ compare the current two-block and default four-block recursive methods to the fixed extrapolating batch, a centered batch and SciPy COBYQA. The primary test is whether either recursive method lowers mean final clean gap relative to the fixed batch at $c=.02$ on **both** new boundary shapes. Report the signs, sizes, paired SEs and frequency and severity of losses regardless of outcome. Also test at $c=0$ as a control and a near-origin case as a safety check. These are finite-sample comparisons with specified errors, not minimax estimates.

## Design

Use 32 independent draw IDs per shape at $c\in\{0,.02\}$. Hash the protocol, executable and all locally imported solver files together before drawing the OS seed. Use separate random streams for shape and learner. Within a draw, reuse the clean shape, offset sign and matrix of private Gaussian columns across methods and noise levels. Each block takes fresh columns of this matrix. The learner has no access to the clean objective or the opponent's state. No tuning, repeat sweeps, or selection by results.

Each clean shape $F$ is minimized at $u$ with $F(u)=0$. Put $z=x-u$.

* **Cycle.** Rotate by a Haar matrix $B$. Write $Dq=(q_i-q_{i-1})/2$ with wraparound. Take $F=\|z\|^2/2+1.5\|DB^\top z\|^2$, $u=B(\sqrt{.9}a+\sqrt{.1}b)$ for normalized alternating signs $a$ and constant vector $b$. These are the top and bottom modes. The difference operator has norm one, so $I\preceq\nabla^2F\preceq4I$.
* **LogCosh.** Use two independent Haar bases $B_1,B_2$ and an independent uniform unit $u$. Let $t=2\sqrt d$ and $F=\|z\|^2/2+1.5\sum_{j=1}^2\sum_i\log\cosh(t(B_j^\top z)_i)/t^2$. Each nonlinear term summed over one basis has Hessian between zero and $1.5I$ by the squared hyperbolic secant formula. **Near** uses the same bases and direction as LogCosh with radius .02. These cases share draws.

Set $\delta=c/\sqrt d$, $f(x)=F(x)-F(0)+s\delta$ with an independent fair sign $s$ fixed before learner draws. Give report zero at zero for free. Error at each paid call is $+\delta$ if its clean value is at most the preceding clean value, $-\delta$ otherwise. The previous site initially is zero. This reactive law opposes decreases, without observing future probes. Count repeated calls. Require exactly 64 new calls, all queries and outputs in the unit ball. Score $F(X)$ separately without showing this value to the solver.

## Algorithms and records

Run recursive.recursive with blocks=2 and defaults, split.fixed and probe.probe with method='center' and all other options at their defaults. Run SciPy 1.16.3 COBYQA in the first 18 Haar coordinates with initial radius .25. Project queries radially to the ball. Give COBYQA 65 evaluations including its initial supplied zero, and keep the best reported incumbent including zero. In case it stops early, use remaining calls for radius-.25 probes in subsequent frame directions (cycling if needed) and include them in that incumbent. Log status, calls, and spare count.

Save per-draw clean gap, origin gap and query checks. Report per-cell mean, SE, empirical 95th percentile, maximum and count worse than the origin. For each recursive method versus each baseline, record signed gap difference (recursive minus comparator), paired SE, wins and losses, 95th percentile and largest difference. Also pair each method's noisy gap minus its exact gap, including radius changes due to the error allowance. Treat absolute differences up to $10^{-12}$ as ties for counts. Use sample SD with denominator 31 for SE and NumPy's linear quantiles. No combining shapes for inference.
