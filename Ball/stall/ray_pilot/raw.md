# A lower bound even with both raw values and arbitrary revisits

**Result.** A private pilot in 128 dimensions chooses at most 31 successive orthogonal lines. It may use up to 62 readings anywhere on these lines, including antipodes, unequal radii and repeat visits. It may select each new line adaptively using all raw replies. Allow any decoder and any unit proposal $v$, including a direction outside the measured span. For every such policy there is a fixed 1-strongly convex, 4-smooth function with starting gap $D=.02592$, minimizer in the unit ball, and one fixed report field of absolute error at most $\delta=.02/\sqrt{128}$ for which
$$
 \Pr(\cos(v,(1-\theta)(-\nabla f(0))+\theta x_*)\ge .60)
 <.000407<.00043 .
$$
The supplied report and true value at zero are both zero. The conclusion also holds with any larger finite number of readings on the same number of orthogonal lines. The restriction concerns the union of the lines used for the pilot. The two final ray queries are outside the pilot.

The [earlier argument](family.md) hid the signed differences. Its even part could have provided independent information. The following construction hides the individual values themselves. It does not imply a bound on the expected gain of the final ray or cover 62 distinct axes or general mixtures of earlier directions.

## The construction

Let $u,w$ be an orthonormal pair and set $Z=.8u+.6w,\ h=-.6u+.8w$. With $\gamma=\sqrt{2D}$, use the [explicit global objective](shell.md#global-objective) in normalized coordinates. The physical function at $\gamma x$ is $\gamma^2 f(x)$. In physical units both $-\nabla f_{\rm phys}(0)$ and $x_*$ equal $\gamma u$, so every mixture in the cosine test is the same vector. The smooth convex penalty used in the objective is a supremum over a compact convex hull with a strongly convex quadratic cost. Its curvature and value identities hold globally.

For $x\ne0$, set $z=Z^\top x/\|x\|$, $r=\|P_{Z^\perp}x\|$, and $t=h^\top x/r$ if $r>0$. A line is good when $(|z|,|t|)$ lies in the [five rectangles](core.md). For the degenerate cases $|z|=1$ declare the line bad. On a good line every normalized report has the form
$$
 \|x\|^2/2-1.25 Z^\top x+j(z,r) .
$$
The two formulas for $j$ are:

- For $r\le.75$, evaluate the [short-radius expression](core.md) for $J(-T)$ with $T$ given by the first eligible rectangle, and add $.034$.
- For $r>.75$, use $H(r)+(W(r)-V(r))/2$ from the [outer calculation](shell.md#a-radial-interval-for-r75).

Both use only $Z$ and the site. The proofs show that either report differs from the true value by at most $.034<\delta/\gamma^2$ on its stated good region. Use these formulas to define an **ideal** field even off the good lines whenever $|z|\le .42$ and $r>0$, using any fixed answer such as zero on remaining sites. The actual field is the ideal report clipped to the clean value's error interval, with the prescribed zero at zero. Scale to physical units. This is one fixed admissible oracle depending on the hidden pair. At each site its response is a function of the site's norm and its two hidden projections.

## Adaptive reduction

Average the hidden pair uniformly, independently of the tape. Expose both latent coordinates to the analysis each time the actual run first uses a new line. All readings on an already exposed line are determined. Conditional on the tape and previous exposures, the residual pair is rotationally invariant in the unused space. The next new axis is chosen using earlier data, so exposing coordinates there has the usual Haar conditional law. Include the normalized perpendicular component of the final pilot proposal if nonzero, then pad to 32 orthogonal axes by a rule depending only on the tape and exposed data. The 32 pairs of coordinates have the law of the first 32 rows of a Haar two-frame. This argument also covers one-sided sites and choosing the second member of a pair after seeing the first.

Success requires the squared projection of $u$ onto those 32 axes to exceed or equal .36. The [joint rectangle calculation](rectangles.md) bounds the probability of this event together with the appearance of **any bad queried line** by .000077. A repeated visit cannot add a new bad line. The proposal axis is included only for the projection calculation.

Couple an ideal run using the same tape. If no queried line was bad, the entire transcript and output agree with the ideal run by induction, even with a data-dependent stopping time. For the ideal run, expose only coordinates of $Z$. Its output depends on the tape and $Z$ alone. The [ideal experiment calculation](family.md#why-adaptive-axes-and-arbitrary-output-are-covered) gives the same bound with $\kappa=.75$, since $u=.8Z-.6h$ and the remaining $h$ is uniform perpendicular to $Z$. It permits a 32nd axis for the output. In particular, **without conditioning on good lines**, the probability of ideal success is below .000330.

The sum is below .000407. Averaging selects one fixed hidden pair with the claimed probability over the private tape. The errors in this construction do not react to any earlier history.

## Verification

All four component checks use rational or integer arithmetic for the final inequalities. The logs print rounded results.

| Component | Certified quantity | Reproduction |
|---|---:|---|
| [Global construction](shell.md) | Outer width < .068 | [Code](shell_check.py) · [Log](shell_check.log) |
| [Inner report](core.md) | Inner width < .06741 | [Code](core_check.py) · [Log](core_check.log) |
| [Joint failure event](rectangles.md) | Probability < .000077 | [Code](rectangle_check.py) · [Log](rectangle_check.log) |
| [Ideal direction](family.md) | Probability < .000330 | [Code](family_check.py) · [Log](family_check.log) |

The proof uses the ideal part of the last script. Its separate bad-axis estimate is only for signed observations. The rectangle estimate replaces that part for raw values.
