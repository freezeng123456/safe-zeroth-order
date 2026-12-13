# Unequal radii rescue flat quadratics but can miss a valley

**Retrospective.** We reused every [frozen transfer frame](../transfer/protocol.md), with no new draws. The [solver](../asym.py) uses the [radius-.63 simplex and asymmetric certificate](../narrow.md), with step $m/4$ (Asym4). Pair uses symmetric radii and $m/2.55$. Sym4 and Asym255 exchange the divisors. All four share the same pilot and use $k-2$ pilot and two confirmation calls. Cal uses its own pilot and one confirmation call. Every method costs $k=d/2$ plus the free zero. Exact readings use the symmetric signed check at $10^{-6}$ for both geometries. Both divisors are globally safe since a certified slope $m$ allows a step $s$ with guaranteed decrease $s(m-2s)$. Only Asym4 has the stated [narrow-band risk bound](../narrow.md).

## Evidence

Mean final gaps in thousandths at $D=.00648$, equally weighting the seven shapes and the indicated laws. Common means alternating and midpoint. Only $d=128$ includes the reactive adverse law. Each cell has 1,024 paired draws there and 256 elsewhere.

| Dimension, laws | Asym4 | Pair | Sym4 | Asym255 | Cal |
|---|---:|---:|---:|---:|---:|
|64, common|5.479|5.562|5.809|5.308|6.388|
|128, common|5.232|5.161|5.507|4.982|6.343|
|256, common|5.039|4.816|5.235|4.734|6.283|
|512, common|4.884|4.542|5.004|4.549|6.243|
|128, all three noisy|5.332|5.342|5.652|5.098|6.388|
|128, exact|4.321|4.097|4.321|4.097|3.441|

The ranking at 128 depends on the error mix. Across the 21 noisy cells each method has at least one cell that never moves. At $D/4$ Asym4 and Pair stall completely in 9 and 16 cells respectively. At $4D$ those counts reverse to 2 and 0. Across 147 cells and 59,136 paired draws per method, none of the five increased the starting gap by more than $10^{-12}$.

At 128 and $D$, the separate scalar diagnostic uses exact pilots and adverse final errors. At curvature 1 Pair stayed still on all 8,192 runs and Asym4 moved on all of them, with mean gaps .006480 and .005418 respectively. At curvature 2.5 both moved on 99.37% and the shorter step raised the mean gap from .005531 to .005852.

Selected paired differences at 128 and $D$, **Asym4 minus rival**, in thousandths. Positive values favor the rival. The last two columns show adverse paired outcomes.

| Shape and law | Rival | Mean | SE | 95th percentile | Maximum |
|---|---|---:|---:|---:|---:|
| Flat scalar, adverse | Pair | −1.061 | .005 | −.820 | −.596 |
| Valley, alternating | Pair | .142 | .004 | .389 | .620 |
| Ridges, alternating | Pair | .716 | .008 | 1.141 | 1.659 |
| Ridges, midpoint | Pair | −.495 | .006 | −.119 | .381 |
| Ridges, midpoint | Cal | −.195 | .020 | 1.071 | 1.975 |

On ridges at 128, asymmetric sites increase the mean curvature penalty from .0504 to .0589 under midpoint errors but cut the error penalty from .0515 to .0173. Alternating errors already make the latter penalty zero for both. At the same divisor 4, the asymmetric change then costs .000156, and the remaining .000560 loss versus Pair comes from shortening the step.

## Why the valley stays put

Write $H=\beta I+E$, $g=-\nabla f(0)$, $q=g^Tv$, $\lambda_v=v^THv$. On the alternating law, $n=k-2$ is even, so the confirmation errors are $+\delta,-\delta$ and cancel the certificate's $2\delta$ deduction. Movement along $v$ requires
$$
 q>K(a,b,\lambda_v)=\frac{(4-\lambda_v)a^2+(\lambda_v-1)b^2}{2(a+b)} .
$$
The symmetric penalty is independent of $\lambda_v$ and equals $\sqrt{1.5\delta}$. At 128, the asymmetric pilot reports mean $z=3.885$ but mean ray curvature is 3.314. The long backward site pushes mean $K$ up to .1140 against mean $q=.0565$. No draw passes, even before choosing the step. Pair moves on 766 of 1,024. At 512 the discrepancy grows to 3.900 versus 2.944 and the asymmetric penalty rises to .1337 even as noise falls.

A **retrospective approximation** quantifies the effect. With $r=n-1$, $p=r/d$, $R=.63$, and $\tau^2=\mathrm{tr}(E^2)-(\mathrm{tr} E)^2/d$, the exact second moment is
$$
 s^2=\mathbb E\|Z\|^2=p(\|g\|^2+c^2/R^2)+\frac{R^2(r-1)\tau^2}{2(d-1)(d+2)}.
$$
Indeed, the linear pilot component is $Pg$ and the balanced alternating errors have fixed squared norm $p c^2/R^2$ after projection through the scaled simplex matrix. For $W_i=u_i^TEu_i$ the spherical fourth moment gives variance $2\tau^2/[d(d+2)]$ and off-diagonal covariance equal to that variance times $(d/r^2-1)/(d-1)$ by conditioning on $u_i$. The simplex Gram matrix gives the last term. Cross terms with $Pg$ vanish by overall sign symmetry and the remaining cross term vanishes by exchangeability and balanced errors.

Substitute $q\approx p\|g\|^2/s$, $\lambda_v\approx\beta+p^2g^TEg/s^2$, and $z\approx\operatorname{clip}(\beta+\mathrm{tr}(E)/d)$. These replacements omit fluctuations in the norm and active components. The [calculation](valley.csv) predicts $(q,K)$ of (.0563, .1093) at 128 and (.0729, .1325) at 512. On multiples of four from 64 through 16,384 the first positive plug-in margin occurs at 112 for symmetric sites and 8,348 for unequal sites. These **approximate movement thresholds** leave actual movement probabilities and performance crossovers unresolved. The frozen frames stop at 512. A direct test on new draws around the latter threshold would discriminate this explanation from persistent stalling.

## Reproduction

Run from the workspace root. The replay verifies saved Pair movement lengths and gaps to $10^{-12}$ and checks all certified decreases. The scalar diagnostics reconstruct $q$ from the recorded exact pilot norm and independently reproduce the saved Pair traces. Cal is taken from the same saved frames.

```sh
source work/env.sh
export PYTHONPATH="$PWD/work/scipy_pkg"
cd outputs/Ball/stall
shasum -a 256 -c asym_study/sources.sha256
"$PY" asym_study/replay.py
"$PY" asym_study/explain.py
```

Scores and costs (archived path `scores.csv`) · Paired gaps (archived path `paired.csv`) · [Certificate terms](diagnostics.csv) · [Grouped means](groups.csv) · [Separate scalar checks](scalar.csv) · [Run log](replay.log) · [Threshold log](explain.log) · Raw arrays (archived path `raw`)
