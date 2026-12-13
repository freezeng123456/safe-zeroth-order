# A second decision at 64 calls

[Protocol](protocol.md) · [Frozen predictions](prediction.csv) · [Diagnostic results](checks.csv) · All paired comparisons (archived path `summary.csv`) · [Blind families](withheld.py) · [Trial code](eval_band.py) · [Score code](score_band.py)

The two late values were worthwhile near the minimizer when the directional signal cleared a curvature-dependent threshold. An exact pilot alone could not prevent a stall. In the clean game the earlier single-value calibration had lower mean gap on all seven shapes at 128 dimensions. These results concern a local regime with initial gap $D=.00648$, fundamentally different from a boundary start.

## Frozen prediction

For an isotropic quadratic of curvature $\lambda$ and exact simplex pilot, let $p$ be the squared projection of the unit descent direction into the pilot plane. Under opposite errors on the two late values the [symmetric policy](../band.md) moves precisely when $p>3\delta/(\lambda D)$. Here $p$ has beta parameters $(k-3)/2,(d-k+3)/2$. This law is a diagnostic, separate from the common error laws. The mean gain prediction integrates the exact step above threshold. The transition occurs as $d$ grows because $\delta=.02/\sqrt d$ falls and $p$ concentrates near one half.

| Curvature | Dimension | Predicted move | Observed move | Predicted gain × 10⁶ | Observed gain × 10⁶ |
|---|---:|---:|---:|---:|---:|
| 1 | 128 | 4.1 × 10⁻¹⁰ | 0 / 8,192 | <.001 | 0 |
| 1 | 256 | .01994 | .01953 | .81 | .74 |
| 1 | 512 | .99691 | .99561 | 222.78 | 224.97 |
| 2.5 | 64 | .45147 | .46240 | 191.87 | 195.01 |
| 2.5 | 128 | .99300 | .99365 | 950.61 | 949.33 |
| 4 | 128 | .9999993 | 1 | 2,429.25 | 2,433.54 |

The binary predictions for curvature 1 passed. This identifies a crossover in **safe movement** under this law. Cost relative to another algorithm also depends on that algorithm's step and the errors it sees.

## Equal budgets and controls

Use 1,024 common orientations per shape at $d=128,D$. All gaps below are clean means multiplied by $10^6$. The midpoint law shrinks the deviation from $1.25\|x\|^2$ toward zero by at most $\delta$. Four fresh shapes follow the three scalar checks. Split and ripple have curvature in the narrow band, valley and ridges are out of band.

| Method | Paid | 1 | 2.5 | 4 | Split | Ripple | Valley | Ridges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair | 64 | 6480 | 5564 | 4024 | 5550 | 5555 | 6480 | 6238 |
| Same sites, half step coefficient | 64 | 6480 | 5344 | 3678 | 5327 | 5334 | 6480 | 6174 |
| Short pilot radius .1 | 64 | 6480 | 6408 | 4024 | 6403 | 6402 | 6480 | 5847 |
| Independent confirmation direction | 64 | 6480 | 6480 | 6480 | 6480 | 6480 | 6480 | 6480 |
| One validation on same pilot | 63 | 6480 | 6480 | 6479 | 6480 | 6480 | 6480 | 6480 |
| Unverified pilot step | 62 | 4528 | 3494 | 4376 | 3483 | 3488 | 7429 | 3398 |
| Extra two pilot vertices | **66** | 6480 | 5467 | 3895 | 5452 | 5462 | 6480 | 6187 |
| Cal | 64 | 6475 | 6480 | 6480 | 6480 | 6480 | 6480 | 5937 |
| Fixed35 | 64 | 6619 | 5277 | 11782 | 5265 | 5270 | 11475 | 4977 |
| Rev | 64 | 6780 | 5301 | 11609 | 5301 | 5303 | 11491 | 5296 |
| Four | 64 | 6481 | 5370 | 9537 | 5386 | 5371 | 9992 | 5171 |

On the midpoint quadratic Pair moved 99.32% of the time. Gap at the 95th percentile was .006207, worst .006480. Relative to Unknown, Cal, Gate, Static and One, each of which stayed at the initial gap here, the mean advantage was .000916 with paired standard error .000012. The protected-control prediction passed. Extra bought another .000097 ± .000003 at two more calls. Shortening the pilot cost .000844 ± .000009 at equal calls. Using coefficient .5 instead of $1/2.55$ helped by .000220 ± .000003 here but lost on five of seven exact shapes. Fixed35 beat Pair here by .000287 ± .000007. The values after ± are paired standard errors, with no multiplicity correction.

Both fresh in-band shapes cleared the predicted .006038 ceiling on all three noisy laws. Under midpoint shrinkage their 95th percentiles were .006221 and .006219, and both worst gaps were .006480. Out of band, Pair never moved on valley under this law and moved 69.73% on ridges, where Cal was better. On exact data the fixed control beat Pair on six of seven shapes. Alternating errors favor the order of the final pair, and Pair won all seven means against Cal, Fixed35, Rev and Four. With adverse errors it beat Fixed35 on five and lost on two. Law sensitivity precludes an overall winner.

## Regressions and baseline checks

At $d=128,D$, across three noisy laws and seven shapes, Pair moved on 16,485 of 21,504 trials with no regressions. Fixed35, Rev and Four regressed on 13,736, 12,374 and 11,205 respectively. The largest excesses above the initial gap were .019190, .017377 and .012060. At $D/4$ their regression counts were 4,490, 4,538 and 4,462 of 5,376. Pair moved on 1,025 there with no regressions. At $4D$ Pair moved on all 5,376 noisy trials. The sample counts reuse orientations across laws.

[COBYQA](coby.py) used 42,684 paid readings in 672 runs, retaining 324 unused calls. The ambient solver spent all its calls initializing and returned zero in every run. The rank-18 control improved mean clean gap on every exact shape but regressed on 82 of 252 noisy runs, with worst excess .001735. These are auxiliary 12-frame comparisons. Every row was paired by matching frame digests.

## Reproduction

Use the local Python environment and SciPy as in the earlier [line study](../../feedback_finite/price/line/README.md). Preserve the existing results. For a fresh replay in a copy, omit raw/, coby.csv and coby_trace.npz from that copy. Run coby.py and eval_band.py, then score_band.py. Archives in raw/ store common hidden frames, costs, individual gaps, lengths and diagnostics. In summary.csv the paired sign is Pair minus competitor, so negative favors Pair. The totals are 828,576 algorithm outputs including auxiliary controls and 55,296 separate paired-probe diagnostic draws. Counts for shared controls are logical budgets.

[Precommitment](pre.sha256) · [Forecast hash](forecast.sha256) · [Fixtures](data.sha256) · [Evaluation](run.sha256). The first evaluation stopped before generating any draws because an imported module with the same name hid the local fixture. The [initial script](setup_copy.py) and error log (archived path `setup_error.log`) are retained. Explicitly importing the local fixture first fixed it. No design or seed changed. The [unequal-radius follow-up](../narrow.md) is subsequent work.
