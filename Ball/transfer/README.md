# The fixed batch won both held-out boundary comparisons

At $d=128$ and 64 paid calls, neither recursive method reduced the mean gap relative to the fixed extrapolating batch on either boundary family. The sign held with exact readings and with reactive errors at $c=.02$. This tests the current recursive algorithms on specific shapes. The minimax advantage proved in [the finite example](../finite.md) concerns a much larger dimension and a worst case over the whole class.

Each noisy comparison below uses 32 paired draws. A positive change means a larger clean gap than Fixed. Uncertainty is one paired standard error.

| Shape | Blocks | Mean change | Wins | 95th percentile of change | Worst change |
|---|---:|---:|---:|---:|---:|
| Cycle | 2 | +.02428 ± .00381 | 1/32 | +.06385 | +.09029 |
| Cycle | 4 (default) | +.06978 ± .00639 | 0/32 | +.13241 | +.17873 |
| LogCosh | 2 | +.00931 ± .00249 | 11/32 | +.03581 | +.05346 |
| LogCosh | 4 (default) | +.02335 ± .00373 | 3/32 | +.05814 | +.08230 |

With exact readings, the corresponding mean changes were +.02028, +.06449, +.00955 and +.02391. The rules differ in step sizes and lose one direction per centered block, so these comparisons cannot isolate the effect of moving the next batch.

## Clean gaps at $c=.02$

Each cell shows the mean and empirical 95th percentile. Near uses the LogCosh directions with minimizer radius .02. Its mean starting gap was .000800. Every method improved on every boundary start. The smaller gaps of the recursive methods relative to Fixed on Near still represented increases over the starting gap on every draw.

| Method | Cycle | LogCosh | Near | Worse than start on Near |
|---|---:|---:|---:|---:|
| Fixed | .7324 / .9055 | .8125 / .9186 | .002896 / .002988 | 32/32 |
| Two | .7567 / .9311 | .8218 / .9278 | .002775 / .002880 | 32/32 |
| Default | .8022 / .9681 | .8359 / .9340 | .002677 / .002760 | 32/32 |
| Center | .7765 / .9483 | .8650 / .9595 | .002291 / .002354 | 32/32 |
| COBYQA | 1.4795 / 1.6249 | 1.1469 / 1.2183 | .001370 / .002265 | 14/32 |

COBYQA searched an 18-dimensional random subspace and used its full allowance in all 192 trials. Its subspace restricts attainable accuracy. All 960 traces passed the budget and ball checks.

[Protocol](protocol.md) · [Source](run.py) · [Summary](summary.csv) · [Paired comparisons](paired.csv) · [Noisy minus exact](noise.csv) · [Raw draws](outcomes.csv) · [Run log](run.log)

## Reproduction and correction

The [initial hashes](first/freeze.sha256) preceded the [seed](seed.txt). The first execution (archived path `first/run.log`) stopped during the first shape's aggregation because the origin vector had five entries per draw. The [single correction](first/fix.diff) retains one copy. The [original script](first/run.py) is preserved. The corrected run used the same seed, draws, protocol, methods and scores. A separate calculation from the raw CSV verified the summaries, quantiles and paired counts.

To replay in a scratch copy of the Ball directory, keep the Python files in place and remove only the four generated CSVs from the scratch transfer directory. With NumPy 2.3.5 and SciPy 1.16.3 and one BLAS thread, run `shasum -a 256 -c freeze.sha256` and `python run.py` there.
