# Use the last value for both a step length and a fresh coordinate

At **128 dimensions, 64 paid values** and **every $0\le c\le .02$**, on the [profile continuum](../continuum.md), one adaptive last site beats every private fixed batch. It also beats every adaptive strategy whose entire query span has rank at most 63, irrespective of the output rule.

| Policy | Worst expected clean gap |
|---|---:|
| 63 pilots and one mixed site | below **.25383** |
| Any private batch of 64 | above **.25386** |
| Any private batch of 64 at $c=.02$ | above **.25482** |
| Any adaptive strategy with query rank at most 63 | at least **.25390625** |
| Any adaptive strategy with query rank at most 62 | above **.26005** |

The two lower bounds for fixed batches use independent choices of admissible errors. The stronger one at .02 uses the extra error allowance. This result concerns a specific family with known initial slope, arbitrary orientation and varying minimizer radius. The full smooth class at this dimension is open.

[Solver](solver.py) · [Rounded table](policy.tsv) · [Interval checker](check.cpp) · [Probability enclosures](make_mass.py) · [Exact fixed lower bound](fixed.py) · [Combined checks](verify.log) · [Frozen transfer plan](transfer/protocol.md)

## Why the last site should leave the pilot span

A length search can find the exact optimum along the observed projection and still lose to one more independent direction. The matched comparisons (archived path `../price/README.md`) and [rank-62 proof](../price/obstruction.md) isolate this cost. The earlier [one-diagnostic rule](../continuous.py) stayed within 63 directions. Here the final observation mixes the estimated direction u with a new orthogonal axis v. A surprising response can reflect either the unknown profile or a new coordinate. Both the displacement along u and a smaller signed displacement along v respond to that same scalar. The method does not have to identify either source exactly.

## Family, oracle and policy

Use unit e, $q\in[0,1]$, $h=1.5$, $A=.233$, $E=A+1/6$, $B=.541$, $C=h+3B=3.123$. Put
$$
 \phi_A(t)=1.5[(t-A)_+^2-(t-E)_+^2],\quad
 \phi_B(t)=1.5(t-B)_+^2,\quad
 \psi_i(t)=ht-\phi_i(t),\qquad
 \psi_q=(1-q)\psi_A+q\psi_B.
$$
The objective is $f(X)=b_0+\|X\|^2/2-\psi_q(e^\top X)$. All objectives are 1-strongly convex and 4-smooth. The minimizer is $[1+(C-1)q]e/(1+3q)$. The objective, including the offset $|b_0|\le\delta=c/\sqrt{128}$, is fixed before the private randomization. Give a free zero report at the origin. Each additional error has magnitude at most $\delta$ and can see the current site, past sites and reports. Unrevealed private randomness stays hidden. The output and sites lie in the unit ball.

1. On 63 orthonormal Haar axes $v_i$, read $.9v_i$. Let $Y=\sum v_i(.405-y_i)/1.35$, $T=\|Y\|$, $u=Y/T$. Use the first axis if $T=0$.
2. After these reports draw a uniform unit v in the orthogonal complement. Read $x=.96u+.16v$. In the decision only, cap T at .95. Write $a=.96T$, $G=\psi_B-\psi_A$ and
$$
 w=\frac{\|x\|^2/2-y_x-\psi_A(a)}{\max(.04,G(a))}.
$$
3. Interpolate the [integer table](policy.tsv) on the two axes $T=.63,.70,.77$ and $w=-.5,-.4,\ldots,1.5$, clamping both inputs to those ranges for lookup. Rows 1–3 divided by 1,000 give F. Rows 4–6 divided by 5,000 give b. Use bilinear interpolation in each grid rectangle. With $k_T=1+3T^2$, return
$$
 X=su+bv,\qquad
 s=(1-F)T\max(1,2.199/k_T)+F T\min(1.5,C/k_T).
$$
The table ensures $0\le F\le1$, $|b|\le.098$. The two proposed lengths are at most .95 because $T/(1+3T^2)\le1/(2\sqrt3)$. The output therefore lies in the ball. The new site has squared norm .9472. It adds a direction on every run.

The table was developed by [numerically optimizing](weighted.py) expected loss on quadrature nodes, with a penalty for mixtures near the middle where verification was hardest. A previous candidate had small numerical margins. Only the final rounded integers enter the proof. No fitted distribution or sampling claim enters the certificate.

## Two distinct obstructions

**Losing one direction.** Take A and a uniform e, exact reports and zero offset. Grant all exact coordinates of e in successive orthogonalized query directions. Adaptive sites and their responses are simulable, including linearly dependent ones. Pad to rank 63. The residual is uniform after each new coordinate, so the expected squared projected length is $63/128$. By strong convexity, loss to e is at least half the squared estimation error. The Bayes estimate is the revealed projection, regardless of where the final output is allowed. Thus worst risk is at least $65/256$. The [stronger B calculation](../price/obstruction.md) handles rank 62.

**Committing to the sites.** Give all 64 projected coordinates even for a smaller batch. Use uniform e, independent profile B probability $v=.358$, zero offset and exact answers. The fixed sites carry no profile information unless one axial argument exceeds A. Conditional on the squared projection $p\sim{\rm Beta}(32,32)$, the projected direction is uniform in 64 dimensions. Give the profile away if any site exceeds the threshold. At other times the granted projection still suffices to simulate all answers.

Relax A by its quadratic strong-convexity lower bound and keep B exact. Conditional symmetry and convexity remove the component outside the granted span. Minimizing the mean along the projection, without a ball constraint, gives
$$
 H_v(p)=(1-v)/2+.780119625v-pm_v^2/2+
 \frac{1.5v(m_vp-B)_+^2}{1+3vp},\qquad m_v=1+v/2.
$$
Each H decreases in p. As an infimum of affine risks it is concave in v, so greater hit probability reduces the lower bound. For $p>A^2$, take $t\le A/\sqrt p$ rounded down to seven decimal places. With $C_{64}=4^{31}/(\pi\binom{62}{31})$, the hit probability is at most
$$
 D(p)=\min\{1,64 C_{64}(1-t^2/2)\,2^{61}
       \operatorname{Beta}(31,31) I_{(1-t)/2}(31,31)\}.
$$
Use zero below the cutoff. This bound integrates the coordinate density $C_{64}(1-z^2)^{30.5}$, using $\sqrt{1-z^2}\le1-t^2/2$ on the upper tail and substituting $(1-z)/2$. Here $I$ is the regularized incomplete beta function. The union bound needs no independence among the sites. Replacing $\pi$ by 3.14159 from below preserves the bound. The [rational calculation](fixed.py) integrates
$$
 (1-D)H_v+D[(1-v)H_0+vH_1]
$$
at right endpoints of 32,768 equal bins, with exact beta masses and downward rounding. The result is above .25386792. This applies throughout the range of c since exact reports are allowed. At .02 the [masked lower bound](../noise.md) gives .25482358.

## Uniform adaptive upper bound

The checker encloses the excess over
$$
 B_A(p)=(1-p)/2,\qquad B_B(p)=C^2(1-p)/[8(1+3p)]
$$
at the **pilot** rank 63. These are convenient references, not claims of exact minima. Their means are $65/256$ and at most .253746 by the [beta moment calculation](../noise_check.py). Write $m=\|Pe\|$, $p=m^2$, where P projects onto the pilot span. Put $L=e^\top u$, $d_0=T-L$, and $z=e^\top v$. Use the pre-cap T in this calculation.

Let W be the norm of the bias vector with coordinates $\phi_A(.9e^\top v_i)/1.35$. As in the [continuum check](../continuum.md), $\|Y-Pe\|\le D_0+W$, where $D_0=.02079$. For $W\le w_0$ let $e_0=D_0+w_0$. On $.503\le m\le .86$ and $w_0\le.06$ we have $T\in[m-e_0,m+e_0]\subset(.42,.95)$ and $L>0$. With $Z=e_0^2-d_0^2$,
$$
 0\le m^2-L^2\le Z,\qquad \sqrt{m^2-Z}\le L\le m.
$$
The pilot errors can affect L and T. They cannot depend on v, which is drawn only after their reports. Conditionally, $z=\sqrt{1-m^2}\,y$ with $(1+y)/2\sim{\rm Beta}(32,32)$. This is the coordinate law on the remaining 65-dimensional sphere.

### Enclosing the diagnostic and output

Set $t=.96L+.16z$, $a=.96T$. On the boxes $t>A$, $a>E$, $G(a)>.04$. For $H(t,a)$ the secant slope of $(t-B)_+^2$ with its continuous definition at equality, direct expansion gives
$$
 w=q+\frac{[1+q(.5-1.5H(t,a))](.16z-.96d_0)
       -1.5(1-q)(E-t)_+^2+\epsilon}{G(a)},\qquad
 |\epsilon|\le.003541.
$$
This error includes the offset. The secant is increasing in both arguments by convexity. $G(a)$ is a concave quadratic after B and linear before B, with peak at $B+1/6$. The code exploits both facts to enclose w.

At fixed T, $X$ is affine in w between consecutive knots. The clean gap is convex in X. Thus only the interval endpoints and enclosed knots of w need checking. At a fixed such decision the loss is convex in q, since it equals an affine mixture of endpoint losses minus
$$
 J(q)=2(1-C/4)^2 q(1-q)/(1+3q),
$$
a concave function. After enclosing **all** possible w in a q bin, checking both q endpoints suffices. This upper bounds even a final error chosen after seeing v.

### Loss arithmetic

With $j=1+3L^2$ and $u_0=Ls$, the excess over the mixture of the two references is bounded above by
$$
 \begin{aligned}
 H_A&=(Z+(s-L)^2)/2+1.5(E-u_0-zb)_+^2-zb,\\
 H_B&=\tfrac12[Z C^2/j^2+j(s-CL/j)^2]-(C-3u_0)zb
       +1.5(zb)^2-1.5(B-u_0-zb)_+^2,\\
 H&=(1-q)H_A+qH_B+b^2/2-J(q).
 \end{aligned}
$$
For A this drops a nonpositive correction when the argument is below A. For B the full-square projection values at $m^2$ and $L^2$ differ by $C^2(m^2-L^2)/[2j(1+3m^2)]$. The final subtraction restores the exact B hinge. The checker encloses $s-L$ and $s-CL/j$ at the two proposed lengths before mixing, using
$$
 CT/k_T-CL/j=C d_0(1-3TL)/(j k_T)
$$
to limit cancellation.

### Order of integration and exclusions

For each q bin and m bin take the interval upper bound in each fresh-coordinate bin. Sum these with the conditional probabilities **before** maximizing over $d_0$ bins. Then combine the W cutoffs $0,.004,.012,.035,.06$ using a running maximum. Weight each increase by the preceding cutoff's conditional upper tail. The [conditional moment proof](../continuum.md) and [mass generator](make_mass.py) bound these tails. The m-bin probability uses the density ratio between $\operatorname{Beta}(31.5,32.5)$ and $\operatorname{Beta}(31,32)$, proportional to $\sqrt{p(1-p)}$. Upper and lower probability bounds are retained for either sign of the integrand. Integrate over m before maximizing over q. This keeps a single clean profile throughout each expected gap.

The exception charge is 2 times the probability for m outside the covered interval and for $W>.06$. To check this, each clean pilot coefficient has the right sign and at least two thirds of the true magnitude, so $e^\top Y\ge2m^2/3-D_0m$. A negative L requires $m\le1.5D_0$, including the fallback convention if $Y=0$. Thus $Ls+zb\ge-1.5D_0-.098>-.13$. Each endpoint loss is below $.5+1.5(.13)+.781<1.48$. On the covered range of m both references are less than .52, so even replacing a negative excess envelope by an exceptional loss costs at most 2.

## Reproduction and numerical scope

The policy guarantee uses real oracle arithmetic. The [C++ checker](check.cpp) uses binary64 intervals. Primitive arithmetic widens by $2^{-44}$ on each side. All nonexact operations here have magnitude below 256, including the reciprocal on the secant's crossing branch where the denominator is at least .004. Exact integer inputs can be larger. The secant for smaller crossing denominators is bounded by the maximum endpoint derivative. Mixed endpoints include extra padding for computing the complementary weight. Use ordinary round-to-nearest, correctly rounded square root and no contraction or fast math. Decimal probability endpoints are written after outward expansion in binary64. The [final aggregation](verify.py) allows an additional $10^{-11}$ for textual rounding.

Run from this directory with NumPy and the Python standard library. The stronger fixed lower bound uses the sibling rational checker. Numbering below refers to uniform q bins with the last index excluded.

```sh
python3 make_mass.py 160 256
python3 make_mass.py 256 384
clang++ -O3 -ffp-contract=off -pthread -std=c++17 check.cpp -o check
./check 160 256 32 200 6 0 200 > weighted.log
./check 256 384 56 400 5 0 2 > left.log
./check 256 384 56 400 5 390 400 > right.log
python3 verify.py
```

The coarse partition alone left two upper-end bins unresolved. Use [fine bins 0–1](left.log), [coarse bins 1–194](weighted.log), and [fine bins 390–399](right.log). Their union is the whole interval. The resulting [verified upper](verify.log) is below .253827224. [File hashes](certificate.sha256).

