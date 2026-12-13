# Transfer check for tilted pairs

Freeze this check before any test runs. It is a diagnostic of the rank mechanism, separate from the earlier frozen panel. Use d=128, k=64 and supplied y(0)=0, N=512 fresh independent Haar frames shared by all cells. Use gap .02592 and a stationary control. For each frame set g=sqrt(2 gap) e1 before the random draw, S=last 64 coordinates, and score

- soft scalar f(x)=||x||²/2−g·x,
- broad spectrum f(x)=||x||²/2−g·x+1.5||x_S||²,
- nonlinear f(x)=||x||²/2−g·x+3(√(1+16||x_S||²)−1)/16.

All three have minimizer g and a linear odd part. All clean functions are fixed before the private draw. Reports have zero clean offset. Compare exact, c=.02 midpoint shrinkage toward 1.25||x||², alternating ±δ starting positive, and opposing error −δ on negative sites and +δ on positive sites only for each adaptive final pair. Use exact pilots in the last diagnostic, including for the fixed paired method.

Methods use the same first axes. Compare Tilt (64), the same tilted primary only (62), untilted Sec30 (62), untilted Sec31 (64), Window1 (64), Simplex34 (64, secant step), and an unverified Fixed32 (64, paired /4). Use radius 1 on the untilted pairs. Report means, paired gap differences against Tilt with standard errors and worse/better counts, p95 and max gaps, movement, regression and augmented selection. Save raw arrays. Confirm the actual callable solver against the diagnostic implementation on the first frame in each cell.

Predict Tilt beats Sec31 in mean gap on soft scalar under exact and alternating observations because the augmented ray recovers all 59 dimensions. Predict the opposite on the broad spectrum and nonlinear shapes under these two laws because the even curvature variation overwhelms the secondary estimate and Tilt retains just 30 primary directions. Expect no regression for any protected method. No direction predicted on midpoint or opposing checks. This check cannot establish an ordering for all error fields.
