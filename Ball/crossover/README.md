# When does moving the next batch pay?

**At 128 dimensions, neither recursive schedule beat the original fixed method on any of four new boundary problems.** At larger dimensions two of the problems changed sign. The first negative means against the original fixed step were predicted on every fresh boundary profile, for both schedules and both error levels. A stronger static step overturned some apparent wins.

[Old losses explained](diagnosis.md) · [Frozen protocol](protocol.md) · [Prediction rule](forecast.md) · [New objectives](withheld.md) · [Implementation](sim.py) · [Archive and checks](#reproduction)

## What changed with dimension

Every primary method used exactly half as many paid values as dimensions, after a supplied zero at zero. Queries and outputs stayed in the unit ball. The objective was fixed before private draws. Results below use exact reports and a specified causal error rule of magnitude $.02/\sqrt d$. This is an instance-level comparison, with no maximization over errors or functions.

| New boundary shape | First lower mean, two blocks | First lower mean, four blocks | Result against the longer fixed step |
|---|---:|---:|---|
| Spire, stiff target directions | None | None | Neither won |
| Shelf, softer target directions | 512 | 1,024 | Both also beat Long at these dimensions |
| Ellipsoid, nonlinear radial term | None | None | Neither won |
| Slant, offset ridges | 192 | 512 | With noise two never beat Long and four first did at 4,096 |

These are first negative means on the grid 64, 128, 192, 256, 512, 1,024 and 4,096. Both noise settings gave the same entries for the first two result columns. On Slant with exact observations, the two-block difference at 192 was only $-.00022\pm.00033$. The first resolved win was at 256. On Shelf at 512 the exact difference was $-.00029\pm.00007$ and 161 of 512 paired draws still lost. With noise at the same dimension the difference was $-.00097\pm.00007$, with 85 losses and a worst increase of .00850. All uncertainties are one paired standard error.

For two distinct analytic controls, a signal along a soft axis and a spherical quadratic, the first negative two-block mean with exact observations was at 192. The [different mechanisms](../finite_moments.md) predict crossings between 134 and 136 and between 184 and 186. Moving a center has no effect on the clean spherical differences. With reactive errors even this case can change at a block boundary.

## Did the forecast transfer?

There were 112 primary comparisons per error setting across four fresh objectives, seven dimensions, two schedules and two baselines. A comparison was resolved when the mean exceeded two paired SEs in absolute value, subject to a numerical tolerance. The descriptive target was at least 80% accuracy with at least half resolved.

| Reports | Correct signs | Incorrect | Unresolved | Mean absolute prediction error |
|---|---:|---:|---:|---:|
| Exact | 108 | 0 | 4 | .000190 |
| Reactive | 101 | 9 | 2 | .000249 |

All nine misses concern pure recentering on noisy Ellipsoid. The forecast approximates adjacent within-block errors and omits the change in the first response after a move. That effect can be as large in order as a single rank loss. Its contribution on Ellipsoid remains to be isolated. Sharing draws, objectives and controls makes the counts dependent. The profiles have only two to four distinguished axes, so this success says little about objectives with a number of special directions proportional to d.

## Adverse outcomes at 128 dimensions

Each entry below compares against Fixed at .02, with 2,048 paired draws per shape. Positive changes hurt. The matched column compares against the identical block layout and step schedule held at the origin. It isolates changing centers, including the resulting change of errors.

| Shape | Blocks | Mean ± SE | Matched | Losses | 95th percentile | Worst |
|---|---:|---:|---:|---:|---:|---:|
| Spire | 2 | +.09147 ± .00043 | +.06193 | 2,048 | .12553 | .24204 |
| Spire | 4 | +.15365 ± .00072 | +.08451 | 2,048 | .21760 | .33193 |
| Shelf | 2 | +.00282 ± .00015 | −.00348 | 1,156 | .01545 | .05841 |
| Shelf | 4 | +.01089 ± .00024 | −.00506 | 1,811 | .03208 | .07622 |
| Ellipsoid | 2 | +.01582 ± .00021 | −.00023 | 2,048 | .03517 | .07884 |
| Ellipsoid | 4 | +.03492 ± .00035 | −.00073 | 2,048 | .06604 | .11103 |
| Slant | 2 | +.00232 ± .00036 | −.01386 | 825 | .03386 | .13498 |
| Slant | 4 | +.02038 ± .00059 | −.01981 | 1,637 | .07087 | .20732 |

The paired table (archived path `paired.csv`) includes exact, noisy, matched-step and matched-rank comparisons. At zero noise Stay and Fixed have radii $\sqrt{2/3}/d$ and $1/d$ respectively. Their comparison includes this and the cap change as well as rank and layout. The [archived replay](diagnosis.md) separates these with gradient diagnostics. The truncated proposal Trim costs two fewer calls and holds the step at .30 throughout.

## Two alternative uses of feedback

The [two-check rule](ray.md) estimates a slope along a proposal and only changes its length when the direction of improvement is certified. It won on Ellipsoid at 128. With errors it lowered the mean gap by .14890 versus Fixed and .05491 versus Long. It lost 29 times against Long, by at most .05643. With exact values it beat Long by .06989 on average, losing 8 times. Its noisy mean improvements on Spire disappeared against Long. On Shelf and Slant it lost to Fixed. Reflect reversed the center on low estimated curvature, beating Fixed on Spire and noisy Slant but losing to Long on both. These are useful conditional results, with no universal advantage.

On the noisy near-optimum task the starting gap was .000477. Fixed, Long, Rec2 and Rec4 regressed on every one of 2,048 draws. Ray and the one-check Safe both held the origin on every draw. Reduced-space COBYQA regressed on 20 of 32. Its noisy mean gaps for Spire, Shelf, Ellipsoid and Slant were 1.098, .706, .915 and 1.297 on those 32 pairs. Restriction to 18 coordinates limits this general-purpose baseline.

## Reproduction

The [first hashes](freeze.sha256) lock prediction code, comparison rules and solvers before any new profiles. The [second hashes](lock.sha256) lock the supplied profiles, numerical forecasts and analysis before the [seed](seed.txt). The [result hashes](results.sha256) cover the raw arrays and CSVs. Dense-vs-reduced checks on [known](check.log) and [fresh](fresh_check.log) cases agree within $3\,10^{-14}$ for Fixed, Rec2, Rec4 and Ray including all readings. COBYQA used 260 fill calls, all on exact Sphere.

In a scratch copy verify both hash lists. Use NumPy 2.3.5 and SciPy 1.16.3 with one BLAS thread. Keep the seed and predictions. After moving the generated draws directory, summaries and baseline CSVs out of the copy, run sim.py, cobyqa.py, analyze.py, then analyze.py with --cobyqa. Each raw array has labels (profile, c, method) and a values tensor with columns gap, maximum site norm, output norm and initial gap.

[Forecast accuracy](score.csv) · [First crossings and sign grids](crossings.csv) · Individual results (archived path `summary.csv`) · Noisy minus exact (archived path `noise.csv`) · [Paired COBYQA](baseline_paired.csv) · [COBYQA summary](baseline_summary.csv) · Raw arrays (generated locally) · [Scoring code](analyze.py)
