# A protected last step that still beats every fixed batch on the continuum

Use 128 dimensions, the supplied zero at zero, 64 more values, and any $0\le c\le .02$. The [same algorithm](guarded.py) works without knowing the precise c.

* For **every 1-strongly convex, 4-smooth objective with minimizer in the unit ball**, it never worsens the start on any run under the stated oracle, even with errors chosen after observing the query.
* On the [continuous profile family](../../continuum.md), it has lower worst expected clean gap than every private fixed batch, including competitors without a safety requirement. This comparison is specific to that family.

| Range | Protected policy upper bound | All fixed batches lower bound |
|---|---:|---:|
| $0\le c\le .005$ | .253715 | .253867 |
| $.005\le c\le .02$ | .254522 | .254587 |

At $c=.02$ the stronger fixed lower bound is .254823. Smaller errors permit tighter guarantees using exactly the same solver. The [unprotected mixed query](../README.md) gives a stronger upper bound at the highest error and can worsen good starts off model. The [simpler exact-reading safeguard](../safe_lab/README.md) gives another construction.

## Algorithm

Use the [63-axis pilot](../README.md), with T capped at .95 for the decision and u its normalized estimated direction. Draw a fresh unit v uniformly in the orthogonal complement. Read $x=Su+\gamma v$ at $S=.96,\gamma=.09$. Let $D=\|x\|^2/2$, $J=D-y_x$, and $\epsilon=.003541>2(.02)/\sqrt{128}$. If $J<.525$, return $ax$ with $a=\operatorname{clip}_{[0,1]}((J-\epsilon)/(2D))$.

Otherwise let $K=\psi_A(ST)$, $G=\max(.04,\psi_B(ST)-\psi_A(ST))$ and $w=(J-K)/G$. The decision table uses T knots $.63,.70,.77$ and w knots $w_j=-.5+.1j$ for $j=0,\ldots,20$. Clamp only for looking up entries. First interpolate linearly in T. At each of the two bracketing w knots take F from the first three rows of the [integer table](policy.tsv) divided by 1,000 and b from the last three divided by 5,000. Form
$$
 s=T\left[(1-F)\max\left(1,\frac{2.199}{1+3T^2}\right)
       +F\min\left(1.5,\frac{3.123}{1+3T^2}\right)\right],\qquad a=s/S .
$$
At knot j take
$$
 H_0=.525-\epsilon,\qquad H_j=\max(.525,K+w_{j-1}G)-\epsilon\quad (j>0),
 \qquad
 R_j=1-\sqrt{1+a(Da-H_j)/2}.
$$
Clip b to $[a\gamma-R_j,a\gamma+R_j]$. Form the point $su+bv$ at each knot **before** linearly interpolating these two points in w. When w exceeds the table, use the nearest endpoint. The table came from surrogate [optimization](design.py) followed by rounding. Safety and risk are checked directly on the rounded table.

## Why guarding the knots is valid

For every active knot j, $H_j\le J-\epsilon$ since the smallest w with nonzero weight on j is $w_{j-1}$ when $j>0$. The free report and the last paid report imply $f(x)-f(0)\le D-J+\epsilon$. Strong convexity thus gives
$$
 f(ax)-f(0)\le a(Da-H_j)=U\le0 .
$$
Indeed $0\le a\le .95/.96$ and $H_j>D$. For the fallback the same inequality uses $H=J-\epsilon$ and the stated clipped coefficient. It ensures that the fallback is safe.

The gap at the start is at most 2 by smoothness at the minimizer. Consequently $U\ge-2$ and $\|\nabla f(ax)\|\le4\sqrt{1+U/2}$ by a gradient step of size $1/4$. A displacement of norm r from $ax$ has clean increase from zero bounded by
$$
 U+4r\sqrt{1+U/2}+2r^2=2[(\sqrt{1+U/2}+r)^2-1].
$$
Clipping b makes $r=|b-a\gamma|\le R_j$. Clipping toward $a\gamma\in[0,.09]$ preserves $|b|\le .098$. Thus the guarded points lie in the unit ball and have no larger objective than the start. Convex combinations preserve both facts. This proof requires only the stated curvature, minimizer and error model. The policy uses real arithmetic in the theorem.

## How the numerical bounds were verified

The [full-range checker](check.cpp) uses the [mixed-site proof](../README.md), including its order of conditioning, secant bounds, profile interpolation identity, beta masses and binary64 rounding conventions. The [small-error checker](small.cpp) changes only the enclosures for the pilot error norm and final error, from .02079 to .005198 and from .003541 to .000886. The actual guard continues to use .003541. The fresh-axis magnitude changes from .16 in the earlier work to .09 here.

On all retained boxes the last scalar argument is above .386 and at most $\|x\|<.965$. Both signals are at least $\psi_A(.386)>.5438$. Thus $J>.54$ and the fallback does not arise. Also $ST>E$ and the signal difference exceeds .04. The computed interval at each knot now includes the knot's own guard. As the actual action is still affine between guarded knots, the same endpoint and knot check covers the continuum of responses. On every exceptional frame, the guaranteed nonincrease bounds the gap by the largest starting gap, less than .781. At any fixed pilot norm the running excess envelope is at least the negative of the reference loss, since it contains the ideal pilot direction with zero perturbation. Therefore adding .8 times the exceptional probability suffices even if this replaces a negative excess. Both calculations use 200 profile intervals, 160 pilot bins and 32 primary signed-error bins. The [full-range log](safe.log) has maximum .254521308 in bin 90. The [small-error log](small.log) has maximum .253714771 in bin 0.

The [zero-error batch calculation](../fixed.py) applies to both ranges. At $c\ge.005$ additionally use the [masking experiment](../../noise.md) with allowance $\delta_0=.005/\sqrt{128}$, setting the offset to $-\delta_0$ and subtracting up to $2\delta_0$ from the zero-offset hinge. It is permitted at every larger allowance. The two endpoint reports are then identical through axial argument .2572 since $1.5(.2572-.233)^2=.00087846<2\delta_0$. The [rational checker](masked.py) substitutes this threshold in the [conditional projection argument](../README.md), yielding [above .25458768](masked.log).

## Post-study replay

The solver was developed after inspecting the [original transfer results](../transfer/README.md). This is a replay on those frames. [Full results](replay.csv) and [dense checks](replay.log) accompany the [script](test_guard.py). It checked 99 full-space transcripts. No regressions occurred. With exact readings every near-start case stayed at zero. Relative to the original unprotected mixed rule, the revised solver reduced mean clean gap by .004074 on the tilted quadratic and .002488 on the elliptic function. It lost .000254 on the oblique ramp. At the half mixture it still lost to the optimized fixed rule by .006513. These outcomes illustrate the cost of aiming for the worst profile.

## Reproduction

Use NumPy and standard Python. Compile with binary64 round-to-nearest and no fast math.

```sh
python3 ../make_mass.py 160 256
clang++ -O3 -ffp-contract=off -pthread -std=c++17 check.cpp -o check
clang++ -O3 -ffp-contract=off -pthread -std=c++17 small.cpp -o small
./check 160 256 32 200 5 0 200 > safe.log
./small 160 256 32 200 5 0 200 > small.log
python3 ../fixed.py
python3 masked.py
python3 test_guard.py
```
