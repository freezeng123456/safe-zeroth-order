# A movement crossover with a provable gap in the wrong direction

The [frozen test](protocol.md) confirms the [valley movement prediction](../asym_study/README.md) on new private rotations. At $d=8348$, Asym4 moved on 492 of 1,024 draws and its clean gap exceeded Pair's by .001201 on average. Pair has a strictly smaller expected gap than Asym4 and Sym4 **for every multiple of four from 456 onward** on this valley with the stated alternating errors. The proof below gives a sufficient threshold only.

The valley has curvature 3.92 off two axes with eigenvalues 1 and 2.35. Its minimizer lies along $(1,-.21)$ and is scaled to gap .00648 at zero. The objective is fixed before private rotation. After free $y(0)=f(0)=0$, add errors $+\delta,-\delta,\dots$ starting with the first paid query, $\delta=.02/\sqrt d$. Every solver pays $d/2$ calls including two confirmations. Asym4, Sym4 and Pair use the same simplex pilot. Window at radius .34 spends two calls per pilot direction. Each draw couples methods through the same Haar frame. We sampled its two active columns by Gaussian Gram–Schmidt and used an implicit Householder simplex. No dimension-square arrays are needed. [Dense solver comparisons](run.log) at 128 agree within $8\times10^{-16}$ on outputs and certificates.

## Observations

Margins are **predicted / observed** means of $q-K$, before truncation. For the signed symmetric method this is the forward margin. Movement uses the actual signed output. Sym4 and Pair share the same movement decision. Margins and gaps are multiplied by 1,000. There are 2,048 paired draws for $d\le256$ and 1,024 elsewhere.

|d|Asym4 margin|Moves|Pair margin|Moves|Window margin|Moves|Asym4 gap|Sym4 gap|Pair gap|Window gap|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|96|-44.634 / -51.160|0.00%|-3.485 / -3.577|38.62%|-2.151 / -2.575|37.99%|6.480|6.443|6.424|6.417|
|108|-48.124 / -53.630|0.00%|-0.013 / -0.192|52.88%|-0.417 / -0.847|44.24%|6.480|6.426|6.398|6.405|
|112|-49.180 / -53.730|0.00%|1.044 / 0.608|57.37%|0.106 / -0.184|50.39%|6.480|6.419|6.388|6.399|
|116|-50.187 / -55.199|0.00%|2.056 / 1.824|62.40%|0.605 / 0.366|53.27%|6.480|6.410|6.375|6.393|
|128|-52.934 / -57.510|0.00%|4.855 / 4.898|74.37%|1.977 / 1.831|60.50%|6.480|6.385|6.338|6.374|
|256|-65.205 / -67.033|0.00%|22.607 / 22.679|99.95%|10.599 / 10.467|97.80%|6.480|6.152|6.012|6.241|
|4096|-15.072 / -15.084|0.00%|59.561 / 59.528|100.00%|32.650 / 32.591|100.00%|6.480|5.573|5.326|6.055|
|8000|-0.844 / -0.858|11.52%|63.587 / 63.594|100.00%|35.999 / 35.983|100.00%|6.479|5.519|5.277|6.055|
|8348|0.006 / -0.022|48.05%|63.812 / 63.835|100.00%|36.193 / 36.211|100.00%|6.475|5.516|5.274|6.054|
|8704|0.832 / 0.820|89.94%|64.029 / 64.037|100.00%|36.382 / 36.356|100.00%|6.463|5.513|5.272|6.055|
|16384|12.512 / 12.503|100.00%|66.970 / 66.994|100.00%|39.011 / 39.045|100.00%|6.236|5.479|5.245|6.054|

At 112 the plug-in sign change locates a broad transition. Pair already moved on 52.88% of draws at 108, where its mean margin was negative. At 8348 the mean Asym4 margin was −.000022 (SE .000022), against +.00000585 predicted. Its correlation with the clean slope $q$ was −.849. Moving draws averaged $q=.081482$ and stopped draws .082394. The larger slopes tend to occur on flatter rays, which attract a larger asymmetric penalty. This explains the selection of weaker slopes. The mean Asym4 step was .000066 versus .025033 for Pair. Holding the divisor at 4, the asymmetric sites cost .000959 in gap. Holding symmetric sites, shortening the step cost .000242.

Selected paired clean gap differences, first minus second, multiplied by 1,000. Positive favors the second solver. No method increased the starting gap by more than $10^{-12}$ in any test. Exact observations change the ranking at 128. The exact Asym4 and Sym4 swap to identical symmetric confirmations, and Window's exact mean gap of .005949 is lower than either.

|d|Law|Difference|Mean|SE|95th percentile|Maximum|
|---:|---|---|---:|---:|---:|---:|
|128|alternating|Asym4 − Pair|.1420|.0030|.3923|.7556|
|128|alternating|Pair − Window|−.0361|.0035|.2452|.6551|
|128|exact|Asym4 − Pair|−.0208|.0005|.0205|.1228|
|8348|alternating|Asym4 − Pair|1.2010|.0010|1.2513|1.2886|
|8348|alternating|Sym4 − Pair|.2419|.0002|.2540|.2639|
|8348|alternating|Pair − Window|−.7803|.0007|−.7428|−.7122|
|8348|exact|Asym4 − Pair|.1634|.0003|.1790|.1912|
|16384|alternating|Asym4 − Pair|.9906|.0007|1.0298|1.0706|

## Finite no-crossover proof

Use exact arithmetic. Write $f(x)=x^T(BI-F)x/2-g^Tx$ with $B=3.92$, $0\preceq F\preceq(B-1)I$, $g\in\mathrm{ran}(F)$, and $G=\|g\|^2$. Assume $g^TF^\dagger g\le h=.005844$, $\mathrm{tr} F\le .02 r$, $r=d/2-3$, $p=r/d$, $d\ge456$ divisible by four, pilot radius $R=.63$ and the alternating law above. These assumptions hold on our valley, with $F$ having positive eigenvalues 2.92 and 1.57. For either $M=$ Asym4 or Sym4 the bound is
$$
\mathbb E[\mathrm{gap}_M-\mathrm{gap}_{Pair}]
\ge \frac{.06\,pG^2}{G+c^2/R^2+R^2\mathrm{tr}(F^2)/(2d)}-.000305.
$$
On this valley ($G=.014602932636\ldots$, $\mathrm{tr}(F^2)=10.9913$) the bound increases with $d$, starting at .000004559 at 456 and reaching .000097770 at 8348. The result concerns these solvers and errors, with no claim of general minimax dominance.

**Ray comparison.** For unit pilot direction $v$, put $q=g^Tv$, $X=(q_+)^2$ and $\lambda=B-v^TFv$. Cauchy–Schwarz gives $\lambda\le B-q^2/h$ and $G\le(B-1)h$, so no output hits the unit cap. For the pilot projection $P$ the balanced errors and zero-sum simplex give $2\bar y/R^2=B-\mathrm{tr}(PF)/r\ge3.9$. The proxy is clipped to 3.9 on every draw. The two final errors cancel the forward certificate deduction. Symmetric sites cost $K_s=\sqrt{1.5\delta}$. With $u=29/30$ and $\ell=1-u$ the uncapped asymmetric penalty satisfies
$$
\frac{K_a}{K_s}=\frac{(4-\lambda)u^2+(\lambda-1)\ell^2}{1.5\sqrt{u\ell}}\ge1\quad(\lambda\le3.7).
$$
The radius cap is inactive by $8\delta/(3u\ell)<1$. The ratio decreases in $\lambda$. For $q\ge0,\lambda\le3.7$, the Asym4 step is at most Sym4's, both within $[0,q/4]$ where true decrease $qt-\lambda t^2/2$ increases. For $q\ge0,\lambda>3.7$, even the optimal ray decrease is at most $X/(2\lambda)$. Hence either method's gap minus Pair's is at least $-X/(2\cdot3.7)\ge .06X-.000305$, since $X\le (B-3.7)h$ and Pair is safe. For $q<0$ Asym4 stays still.

**Step comparison.** Put $a=1/2.55-1/4$ and $b=(1/2.55+1/4)/2$. The Sym4 gap minus Pair's is $awY(1-bw\lambda)$ with $Y=q^2$ and $w$ the certified symmetric magnitude divided by $|q|$ (zero for $q=0$). The signed check gives $0\le w\le1$ in either orientation. For $q>0$ it gives $w=(1-K_s/q)_+$. The gap difference is concave in $w$. At $w=1$ and $.45$ it is at least $.06Y-.000305$ because
$$
(abw^2/h)Y^2+[aw(1-bwB)-.06]Y+.000305>0
$$
has a positive leading coefficient and negative discriminant. When $.06X\le.000305$, the endpoint $w=0$ also gives the required bound $.06X-.000305$. Otherwise $q>\sqrt{.000305/.06}$, so $w\ge.45$ already at $d=456$. Concavity on the respective intervals proves the pointwise bound for both solvers, including reversed symmetric decisions.

**Averaging.** Write $Z$ for the unnormalized pilot estimate in ambient space. Its mean is $pg$, by sign symmetry of the quadratic and error terms. Its [second moment](../asym_study/README.md) is bounded by
$$
\mathbb E\|Z\|^2=p(G+c^2/R^2)+
\frac{R^2(r-1)(\mathrm{tr}F^2-(\mathrm{tr}F)^2/d)}{2(d-1)(d+2)}
\le p(G+c^2/R^2+R^2\mathrm{tr}(F^2)/(2d)).
$$
Here $\mathrm{tr}F^2$ denotes the trace of $F^2$. Then $pG=\mathbb E[q\|Z\|]\le\sqrt{\mathbb E X\cdot \mathbb E\|Z\|^2}$. Substitution finishes the proof. The ratio previously used as a plug-in prediction gives a rigorous lower bound on the root mean squared positive slope.

[Exact checks](proof_check.py) · [Check log](proof_check.log) · [Scores](scores.csv) · [All pairings](paired.csv) · Raw statistics (archived path `raw`)

## Reproduce

From the workspace root, source work/env.sh, export PYTHONPATH="$PWD/work/scipy_pkg", then change to outputs/Ball/stall/valley_test. Run shasum -a 256 -c pre.sha256 followed by "$PY" proof_check.py and "$PY" trial.py. The protocol and source hashes predate sampling. The post-test proof and the Window plug-in extension were not preregistered. Trial code also reports each method's exact-reading control. Frame generation uses batches of 32 for deterministic replay.
