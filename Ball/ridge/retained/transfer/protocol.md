# Does retaining the last axis help off model?

Freeze before new shapes or random orientations. At d=128 take the supplied origin report and 64 more calls. The question is whether the fixed 64-direction competitor loses its advantage on typical profiles or only in a family maximum. Test the certified continuous family at q in 0, .25, .5, .75, 1 and three new one- or two-axis profile families. Include one with anisotropic curvature, one with smooth nonquadratic curvature and one that changes the shape away from the tested endpoints. Evaluate their principal instances and one near-start instance per family. Supply only function values to solvers.

## Prediction

At equal budget the [retained-axis method](../solver.py) should improve the worst of the two endpoint means over [single diagnostic](../../continuous.py), both exact and noisy. It will still lose to the optimized fixed rule at q=.5. Its fresh displacement should help at least one off-model boundary shape versus holding that displacement at zero. I expect no general off-model win against the best fixed baseline and at least one noisy near-start regression for the unprotected rule. The safety variants below must have zero observed regressions to count as practical safeguards. Any positive gap increase beyond roundoff falsifies the hard version. Distinguish losing to another method from regressing relative to the start.

## Comparisons

Use the frozen .90 pilots, .96 along their estimate plus .16 on a fresh axis, with the rounded table. Include identical observations with the fresh displacement set to zero. Also compare against the original one-diagnostic rule, the fixed linear-projection rule at the precomputed weight (archived path `../../price/predictions.txt`), fixed length .8, and the two-value derivative step from the price study. Include a general-purpose COBYQA control in an 18-dimensional random subspace with 64 paid calls after the supplied zero on a 32-draw subset. Report extra-call verification separately if used.

Two hard safeguards are prespecified. A segment rule returns only the projection of the candidate onto the final query segment, clipped to the interval certified by the last report and strong convexity. A ball rule keeps as much of the candidate as possible using $a$ equal to its nearest coefficient on the segment, clipped to this certified interval. If x was the last query and y its report,
$$
 U(a)=a(y+2\delta)-a(1-a)\|x\|^2/2,\quad
 R(a)=1-\sqrt{\max(0,1+U(a)/2)} .
$$
Move from $ax$ toward the proposed output by at most $R(a)$ whenever $U(a)\le0$. Use zero if the segment is empty. This follows from $f(0)-f_*\le2$, the gradient norm bound and smoothness. A diagnostic with one **extra** reading at the actual output uses the analogous safe segment rule.

## Sampling and reporting

Use 16,384 paired Haar orientations per instance for exact readings and $c=.02$. Noisy runs use two causal laws. First, take additive offset $+\delta$ and give error $+\delta$ if the current clean value is at most the previous clean value, $-\delta$ otherwise. Second, take zero offset and give error $\delta$ times the sign of the site's projection on the first hidden axis. Both start with the supplied report zero. Draw fresh seeds after shapes are fixed. Save per-draw gaps, cell summaries, comparisons, losses against each baseline, paired standard errors, 95th percentiles of disadvantage, maximum disadvantage and regression rates. Keep the shape code and method choices frozen after disclosure. Test vectorized simulation against independent full-space calls. Report which conclusions are predictions, observed comparisons or proofs.
