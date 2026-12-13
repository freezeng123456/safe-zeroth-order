# Frozen test of a final curvature reading

**Question.** When does a protected one-reading calibration pay for losing a direction? The main budget is $k=\lfloor d/2\rfloor$ after the free zero. The class, legal sites, absolute noise scale and worst-case criterion are [as before](../../../README.md). This transfer experiment concerns paired performance on individual functions. The [asymptotic separation](../README.md) applies to a designed family, and [its finite obstruction](../no_cross.md) warns against predicting a general advantage.

## Rules

Use common random frames. Take $k-1$ pilot values, a single report along the measured direction at $r=\min(1,\|Z\|/2)$ and the [calibrated step](calibrate.py). Here $Z$ estimates the negative projected gradient. Include its unprotected proposal, the shorter of that proposal and the trial radius, and the protected step with $k$ pilot values costing **one extra call**. Compare to these same-frame rules.

- Fixed steps .30, .35 and .40 times the measured negative gradient using $k$ values, and .35 at equal pilot rank $k-1$ with an unused last reading. Also normalize the full estimate to length $\sqrt{k/d}$, motivated by the unknown isotropic boundary model. Cap every output at radius one.
- Include the [earlier two-purchase ray rule](../../../crossover/ray.md) and [norm-adjusted two-batch and four-batch rules](../../transfer/protocol.md) exactly as previously tested. The extra-call calibration is excluded from equal-budget win counts.
- At 128 include 18-coordinate and full ambient COBYQA as in the [previous test](../../transfer/coby.py), using 12 common draws per shape, law and radius. Report actual call use.

Use the same exact and noisy pilot conventions as the preceding transfer. In exact arithmetic take h=$10^{-6}$ with orthogonal axes, except for the earlier Ray implementation which keeps its own schedule. For noise use h=.1 and the tilted frame with squared common component $\max(.1,1/m)$ on $m$ sites. All tilt axes are private. Use $c=.02$ alternating paid errors starting with positive, $f(0)=0$. At 128 also include the previous reactive law with $f(0)=\delta$ and error $-\delta\operatorname{sign}(f(x)-f(0)-1.25\|x\|^2)$. Noisy observations are scored on the clean gap. Numerical error is outside the ideal theorem.

## Forecast before the draws

Take independent new low-rank anisotropic and nonlinear families. Use their clean formulas to compute a forecast via [predict.py](predict.py) **before drawing tapes**. The forecast approximates only the pilot direction law using its exact first two moments in the distinguished subspace. It uses a zero-radius pilot limit and the actual scalar trial and safety formulas. Predict Cal minus Fixed35 and Cal minus Ray, including the different ranks. The numerical success criterion is at least 80% correct signs in exact boundary cells with predicted magnitude above .001, counted across the two contrasts. A noisy-data check is exploratory. Also report the mean gap to the best single fixed length in hindsight among .30, .35, .40 and normalized, separately on each shape. That oracle is a conservative reference. It uses the test distribution to select its method.

Expect no uniform win. On quadratics, calibration's benefit over a fixed coefficient $b$ before clipping is the matched-rank decrease $\|Z\|^2(1-bK)^2/(2K)$, with $K$ the actual directional curvature. This must exceed the expected gain of the missing direction. For isotropic curvature $K$ with an interior fixed step this means $(1-bK)^2>1/k$. At 128 and $b=.35$ the indifference interval is $[2.5,\,3.214286]$ before clipping. Near its middle calibration should lose at 128. When the optimal direction is much longer than the fixed step or much shorter, the added call can pay. Nonlinear variation in curvature between zero and the trial radius can negate this prediction. The exact safety certificate should remove all near-start regressions, potentially by remaining at zero.

## Reporting

Test $d=64,128,256,512,1024$. Use 1,024 paired draws at 128 and 512 elsewhere for boundary minima. At 128 also test near minima of radius .02 with 256 paired draws. For every main cell retain original gaps and report mean, paired standard error, frequency of loss, 95th percentile and maximum loss, along with regressions from zero. Report the effect of capping and the cost of lost rank. Keep shape files, predictions and seed hashes separate from the prior studies. Do not change the policy on seeing outcomes.
