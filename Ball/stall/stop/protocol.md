# Can early stopping pay for more independent directions?

Freeze the algorithm, forecast, controls and seed before generating this test. Do not change pilot budgets, scales or step on these draws.

Main setting d128, k64, D=.02592. Use exact, midpoint, alternating and adverse laws as in [the earlier test](../spectrum/protocol.md). At d64 and 256 use the same D and omit adverse. At d128 include .00648 and .00162. Reuse all seven earlier shapes but draw new orientations. The claims concern transfer to new tapes on known shapes. At d128 also use two new quadratics of fixed spectra across independent random rotations to challenge the early-stopping prediction. For each choose the gradient equally spread over active coordinates, then scale to prescribed gap. The first has eigenvalues 1 and 4 with equal multiplicity. The second alternates 2.3 and 3.7 with equal multiplicity. The isotropic background is the larger value. This choice fixes the gradient-norm effect before trials. At d128,D use 512 paired orientations for each of nine shapes, elsewhere 128 each. Use prior COBYQA traces only for a separately labelled retrospective comparison if needed. The primary contrast holds the final step and all parameters fixed.

## Forecast

Let p_m be the squared projection of the unit negative gradient onto the first m paired axes. On quadratics and a paired pilot at radius one, all bounded errors give the event bracket
$$
 \Pr\{p_m\ge((T_m+\sqrt m\delta)/\|g\|)^2\}
 \le\Pr\{\text{stopped by }m\}
 \le\Pr\{p_m\ge((T_{m_1}-\sqrt m\delta)_+/\|g\|)^2\}.
$$
Here $T_m$ is the [algorithm threshold](renew.py) and $m_1$ the first decision time. The beta survival at $(T_m/\|g\|)^2$ is the central forecast. Store all rows before drawing directions. The lower inequality follows since failure to stop implies the m-th test was evaluated and failed. Every prefix has projected norm at most the m-th one, giving the other side. No conditional independence after stopping is presumed. At the main setting compare all observed cumulative stopping probabilities under midpoint errors to the bracket, allowing three binomial standard errors for sampling, and measure the maximum discrepancy of the central approximation.

Predict that early stopping increases average measured rank by at least 8 directions on each of the two new quadratics under midpoint errors and that their mean gaps improve over continuing paired probes with the identical last step. Predict smaller advantage on the old soft spike than on both new quadratics. Stress the failure of this approach on smooth bend where the degree of gradient asymmetry is uncontrolled. At the smallest gap predict no stops on either new quadratic for the radius-one version under midpoint errors.

## Equal-cost and diagnostic controls

Use Renew1 (radius 1, L=0), Renew28 (radius .28, L=.25), and the same terminal steps without stopping (Continue1 and Continue28). Include Sec31, Tilt, Window1, Window34, Simplex34, Pair, Ray, Cal, Fixed35, FixedPair, Rev and Four. These all cost k values. Restrict the tilted solver to k−4 pilot probes and the two final pairs as in its implementation. At the same k and on the same renewal branches, turn off the aggregate slope remeasurement by using the uncorrected simplex estimate instead and still paying both reserved values. Include a matched-rank measurement using the same fresh simplex and raw estimate but omitting its remeasurement (k−2 on early stopping, k otherwise). Their outputs should coincide. Report actual logical costs.

For each cell store the paired gaps, ranks and early decisions on disk. Report mean gaps, paired SEs, p95, largest adverse losses, regression frequencies, and rank versus step or pilot cost. A decline versus a full simplex, Cal or unprotected fixed baseline is meaningful even if continuing paired probes is worse.
