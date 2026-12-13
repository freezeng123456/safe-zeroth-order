# Protection close to the starting point

[Safeguard and proof](../safe.md) · [Frozen protocol](protocol.md) · [Source](run.py) · [Checksums](freeze.sha256) · [Seed](seed.txt) · [Per-family results](summary.csv) · [Individual instances](outcomes.csv)

All 192 instances passed both inequalities in the [safeguard theorem](../safe.md). The dimensions were 64 with 32 paid readings and $c=0.5$. The last two methods spend one of the 32 calls to check a candidate after 31 readings. The 31-call row alone is diagnostic. A reactive error opposes progress along the direction of the minimizer.

| Minimizer radius | Method | Mean gap | Worst gap | Worse than start | Better than start |
|---|---|---:|---:|---:|---:|
| Below 0.25 | 32 directions | 0.03116 | 0.10694 | 130/131 | 1/131 |
| | 31 directions | 0.03041 | 0.10578 | 131/131 | 0/131 |
| | Accept only confirmed decreases | 0.00845 | 0.07908 | 0/131 | 0/131 |
| | Segment safeguard | 0.00845 | 0.07908 | 0/131 | 0/131 |
| At least 0.25 | 32 directions | 0.24978 | 0.88550 | 12/61 | 49/61 |
| | 31 directions | 0.25518 | 0.88494 | 12/61 | 49/61 |
| | Accept only confirmed decreases | 0.30406 | 1.12550 | 0/61 | 12/61 |
| | Segment safeguard | 0.29492 | 1.01548 | 0/61 | 15/61 |

The safeguard returned the origin on every near instance. For larger radii it certified three additional moves over simple acceptance and prevented every increase. Its mean gap there was **higher** than that of the unprotected method. For this sample the price of safety was usually a rejected move, with relatively little loss from buying one fewer direction.

The study measures two specified families and one error mechanism. The all-instance guarantee comes from strong convexity. Use Python with NumPy and assertions enabled. In a scratch copy run **shasum -a 256 -c freeze.sha256** and **python run.py** to replay.
