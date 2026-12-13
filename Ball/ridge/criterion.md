# An adaptive advantage has a two-profile witness

For an arbitrary compact family of profiles with a shared linear region, the limiting advantage of feedback is decided by a **one-dimensional interval intersection**. If feedback helps by a positive amount, two profiles already exhibit the full limiting difference between the optimal fixed-batch value for the family and the family-wide adaptive benchmark. These two profiles can be distinguished with just one responsive value in high dimension. A many-profile policy need not know which pair is critical.

This gives a sign criterion, a finite-budget inequality and an algorithm that does not fit a profile. It covers the shared-gradient model below. It does not reduce the entire smooth optimization problem to one dimension.

## Setting and the two scalar quantities

For each d let $f(x)=\|x\|^2/2-\psi(e^\top x)+b$ with unknown unit e, fixed before private draws, and $\psi$ in a fixed compact family $\mathcal P$ in $C^1[-1,1]$. Each profile is concave, its derivative is 3-Lipschitz and nonnegative, and $\psi'(1)\le1$. On $[-\rho,\rho]$ all profiles are $ht$ for known $h>0$ and $0<\rho\le1$. Extend by endpoint slopes. These assumptions put the functions in the original 1-strongly convex, 4-smooth class with unconstrained minimizer in the unit ball. All sites and output lie there. The initial report is zero, $|b|\le\delta=c/\sqrt d$, and each paid error is at most $\delta$ with the usual freedom to react to the history and current query.

At fraction $0<\alpha<1$ define
$$
 J_\psi(p)=\max_{0\le s\le1}\{\psi(\sqrt p\,s)-s^2/2\},\qquad
 L_\psi(s,p)=J_\psi(1)+s^2/2-\psi(\sqrt p\,s).
$$
For a projection of e of squared length p, s is the chosen distance along its direction and L is the resulting clean gap. Put
$$
 A(p)=\max_\psi\min_s L_\psi(s,p),\qquad
 B(p)=\min_s\max_\psi L_\psi(s,p).
$$
For $k/d\to\alpha$ and $c=c_d\to0$, the minimax worst expected gap over all orientations and profiles tends to $A(\alpha)$ for private adaptive methods and $B(\alpha)$ for a private batch. The profile may depend on d. Fixed c is not covered by this limit. The [finite .02 result](continuum.md) needs its own certificate.

## Sign criterion

For $a=A(\alpha)$ form the closed intervals
$$
 I_\psi=\{s\in[0,1]:L_\psi(s,\alpha)\le a\}.
$$
Each is nonempty by definition, and convex by strong convexity. The two limits agree precisely when the intervals have a common point. Otherwise there are two disjoint intervals, since a family of compact intervals with pairwise intersections has a common point.

More strongly, let $s_*$ minimize the maximum loss and suppose $B>A$. The minimizer is interior. At zero all profiles have negative derivative and if one increasing-to-the-left maximum were minimized at one then at least one active profile would attain its own minimum there, giving $A=B$. At $s_*$ there must be two active profiles with derivatives of opposite sign. Indeed compactness and the continuity of the derivatives imply the directional derivative of the maximum is the largest directional derivative among active profiles. An active derivative of zero would again imply equality. Weight the two derivatives to cancel. The weighted mean loss has its minimum at $s_*$ and its value is B. These two profiles alone have batch value B and adaptive value at most A. Their own adaptive gain can be larger than $B-A$.

If the family is convex and the profiles have one common minimizing radius, their gap is affine in the profile. Averaging the two active profiles would give a profile whose minimum loss is B, a contradiction. This recovers the [common-minimizer obstruction](convexity.md). Varying the minimizing radius removes that particular obstruction. It does not guarantee an empty intersection.

## Bounds that explain the limit

Set $p_*=k/d$. For a Haar j-plane let $P_j$ denote the squared projected length of a fixed unit vector. It has mean $j/d$ and variance $2(j/d)(1-j/d)/(d+2)$. Write
$$
 A_{d,k}=\max_{\psi\in\mathcal P}\{J_\psi(1)-\mathbb E J_\psi(P_k)\}.
$$
Granting the profile and exact inner products, a uniform orientation still reveals at most one fresh spherical coordinate per query. Conditional symmetry and convexity force an optimal action into the observed span. The [sequential projection proof](convexity.md) applies without any common minimizing radius. Thus even with reacting errors $R_{\rm ad}\ge A_{d,k}$.

The function J is concave and $h^2/2$-Lipschitz in p. To see concavity, substitute $x=\sqrt p\,s$ and maximize $\psi(x)-x^2/(2p)$ over $x\ge0,\ x^2\le p$. The objective is jointly concave and the constraint convex. For $p>0$ the unique optimal length has $s\le h\sqrt p$, so the derivative in p is at most $h^2/2$ by the envelope theorem, or by sandwiching difference quotients. Continuity at zero gives the global bound. Consequently
$$
 A(p_*)\le A_{d,k}\le A(p_*)+(h^2/2)\sqrt{\operatorname{Var}P_k}.
$$

For a batch, use a prior on at most two active profiles attaining B at $p_*$, as above. In the equality case one maximizer of the minimum suffices. Give the batch the projection of a uniform e in a padded k-plane containing all sites. With exact reports and zero offset all sites are uninformative about the profile if $|e^\top x_i|\le\rho$ for all i. The complementary probability is at most $2k\,\Pr(Z_d>\rho)$ where $Z_d$ is a unit-sphere coordinate. The event is determined by that projection, independently of the profile. Conditional on the projection, minimizing the average loss gives the prior mean of $J_\psi(1)$ minus $J_{\bar\psi}(P_k)$ with mean profile $\bar\psi$. Concavity and the bound 8 on feasible gaps imply
$$
 R_{\rm batch}\ \ge\ B(p_*)-16k\,\Pr(Z_d>\rho).
$$
As an upper bound, query at radius $\rho$ along k orthogonal Haar axes. Estimate the projection using coordinates $(\rho^2/2-y_i)/(h\rho)$ and normalize it. Use the fixed optimal length for $B(p_*)$. The projection estimate has vector error $\epsilon_k=2\delta\sqrt k/(h\rho)$. Its direction has actual alignment with e at least $\sqrt{P_k}-2\epsilon_k$, also true for an arbitrary direction in this span if the estimate is zero. The profile slope on the full interval is bounded by $h+3$. This gives
$$
 R_{\rm batch}\le B(p_*)+(h+3)\left(2\epsilon_k+\sqrt{\operatorname{Var}P_k/p_*}\right).
$$
The lower and upper approach B since the cap probability decays exponentially at fixed positive $\rho$.

## An adaptive method with an explicit rank price

Reserve j calls. Use the preceding projection estimate with $k-j\ge1$ axes to choose a direction u, then optimize the scalar objective $s\mapsto f(su)$ on $[0,1]$. Let $\eta_j$ bound the scalar regret relative to the best length on this ray. The [implementation](search.py) supports one simultaneous last batch or a sequential search. The risk obeys
$$
 R_{\rm ad}\le A_{d,k}+\frac{h^2j}{2d}
       +\frac{4\delta^2(k-j)}{\rho^2}+\eta_j .
$$
Indeed use nested Haar spans. The rank term follows from Lipschitz continuity of J. Put $r=\sqrt{P_{k-j}}$, $l=e^\top u$. For $l\ge0$, the good projected length is at most $hr$ and reusing it along u costs at most $h^2r(r-l)\le h^2(r^2-l^2)\le h^2\epsilon_{k-j}^2$. For $l<0$ the projection norm is at most the estimation error. Staying at zero costs at most $h^2r^2/2$. This argument permits adaptive errors and includes the unknown offset.

* **Two batches.** Use $s=i/j$ for $1\le i\le j$ and include the supplied start in the comparison. Return the point with the lowest report. The endpoints are covered and any interior optimum has zero slope, so $\eta_j\le1/(2j^2)+2\delta$. For exact readings the continuous optimum in this bound is $j=(2d/h^2)^{1/3}$. With errors replace the denominator by $h^2-8c^2/\rho^2$ when positive. Otherwise use the largest eligible j. The code checks eligible integers directly.
* **Sequential length search.** For $j\ge3$ evaluate 1, then use the golden section for $j-2$ interval reductions. Retain every reading and return the lowest including zero. For $\gamma=(\sqrt5-1)/2$, $\eta_j\le2\delta+\max(\gamma^{2(j-1)}/2,2\delta/\gamma)$. To see this, at the first wrong exclusion of the true minimum, convexity bounds the gap of the discarded-side interior sample by $2\delta/\gamma$ via the ratio of the outer interval to the sample spacing. Keeping the best reading costs at most another $2\delta$. If the minimizer is never lost, both surviving endpoints and one interior sample were read. The largest surviving spacing is $\gamma^{j-1}$, so the nearest recorded point is within half that distance. Boundary minimizers were read. Only one new call per reduction is needed after the initial pair.

Thus a simultaneous last round gives overhead $O(d^{-2/3}+c^2+c/\sqrt d)$ over $A_{d,k}$, and sequential search gives $O(\log(d)/d+c^2+c/\sqrt d)$, with constants depending on the fixed family. These are upper rates, not lower bounds on required calls.

## When one last value suffices

For the two active profiles above, opposite derivatives imply that their values differ at some $0<t<\sqrt\alpha$. Reserve one call, probe the estimated direction at distance $t/\widehat r$ when $\widehat r\ge t$, and identify the closer predicted value $t^2/(2\widehat r^2)-\psi_i(t)$. On the high-probability event $\widehat r\ge t$, the scalar argument differs from t by at most $\epsilon_{k-1}$ and the offset plus error has magnitude at most $2\delta$. The wrong profile is impossible once $(h+3)\epsilon_{k-1}+2\delta$ is below half the value separation. On failure use zero. For the identified profile use its optimal projected action at the estimated length. Uniform continuity or the same projection perturbation argument gives convergence to the pair's adaptive value. This is a witness result. The golden search and grid methods above handle an arbitrary allowed collection.

## Exact envelope of the continuous example at half budget

On the [interpolated family](continuum.md), $\psi_i(x)=1.5x-\phi_i(x)$. All profiles share a linear region of radius .233. Write $v=s/\sqrt2$. At $v=.5615$ the two endpoint losses coincide at
$$
 B(1/2)=.25+.0615^2=.25378225 .
$$
Indeed the A loss there is $.5+v^2-v$ and the B loss is $.780119625+v^2-1.5v+1.5(v-.541)^2$. Their derivatives in v are $.123$ and $-.3155$. Every interior mixture has the corresponding average loss minus the nonnegative correction J from the example. The two endpoints therefore certify the maximum at this action and its optimality.

The adaptive limit is $A(1/2)=.25$. The A endpoint has this optimum. For B weight q evaluate at $v=[1+2.123q]/[2(1+1.5q)]$. Here $v\ge.5>E$. Upper-bound the B hinge by its full square. Substitution bounds the gap by
$$
 .25+\frac{q(-.0635+.00178225q)}{(1+1.5q)(1+3q)}\le .25.
$$
A single final query can attain this limit over the entire continuum by probing at a fixed axial argument between .4 and .54. The two hinge values there differ, so the response identifies the mixture weight up to vanishing error. The [finite algorithm](continuous.py) instead uses a bounded interpolation weight calibrated for errors at 128.

## Stronger finite bounds

The finite comparison can be made before taking the scalar limit. Put
$$
 C_{d,k}=\max_{\pi}\left[\int J_\psi(1)\,d\pi(\psi)
                  -\mathbb E J_{\bar\psi}(P_k)\right],
 \qquad\bar\psi=\int\psi\,d\pi(\psi)
$$
for probability laws on the profile set. Then
$$
 C_{d,k}-16k\Pr(Z_d>\rho)\le R_{\rm batch},
 \qquad R_{\rm batch}\le C_{d,k}\quad(c=0).
$$
The lower argument uses the optimizing prior in the same cap proof. For the upper, optimize over the closed convex hull of pairs $(\psi,J_\psi(1))$. Compactness gives a maximizer. The [directional derivative argument](convexity.md) applied to both components gives a single optimal radial response to the maximizing mean profile at each projected length. The free scalar component retains the average minimum rather than replacing it by the minimum of the average. In particular $C_{d,k}=A_{d,k}$ implies noiseless equality at that exact d and budget.

For a simpler quantitative correction put $a=\sqrt{p_*}$, $r=\sqrt{P_k}$. For any fixed length s,
$$
 \mathbb E L_\psi(s,P_k)-L_\psi(s,p_*)
 \le [hs/(2a)+1.5s^2]\mathbb E(r-a)^2,\qquad
 \mathbb E(r-a)^2=2a(a-\mathbb E r)\le \operatorname{Var}(P_k)/p_* .
$$
This follows by smoothness at $as$. The lengths optimal for the single-profile and robust problems are at most $ha$. A normalized estimate at fixed length s adds at most $2(h+3)s\epsilon_k^2 E[1/r]$ because $r-l\le 2\epsilon_k^2/r$, by resolving the projection along the estimated direction. For $k>2$, $E[1/r]\le\sqrt{(d-2)/(k-2)}$. Thus the finite curvature and pilot terms at fixed sampling fraction can be bounded by $O(d^{-1}+c^2)$.

See [one or two responsive readings](responsive.md) for a guarantee that depends on the available gain itself.
