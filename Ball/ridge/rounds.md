# One feedback bit can replace a linear number of responsive sites for exact attainment

Consider the noiseless unit-ball problem with $k=\lfloor d/2\rfloor$ paid values and one supplied zero. This is a result on a specified family of 1-strongly convex, 4-smooth functions. The unknown unit orientation and profile are fixed before private randomness. Policies are measurable. All observations and decisions here use exact real arithmetic.

For **all sufficiently large finite dimensions**, let $M_d$ be the risk at one endpoint with k exact directional coordinates given, as defined below.

* The unrestricted minimax value equals $M_d$. Two successive responsive sites after $k-2$ fixed pilots attain it. Only one bit from the first of those two responses selects the last location.
* If the final sites must be submitted together after the fixed pilots, **every method with at most $\lfloor d/8\rfloor$ responsive sites has worst expected gap at least $M_d+e^{-10d}$**. There is no conditioning restriction. This includes sites arbitrarily close to linear dependence.
* [A simultaneous construction](parallel_upper.md) with $\lfloor .085d\rfloor$ pilots and all remaining calls in the second batch attains $M_d$. Thus the number of responsive sites needed for exact two-batch attainment has order d.
* With just one responsive site the excess can be at most $C e^{-c_1 d}$ for positive constants. The linear requirement concerns **exact** attainment. It gives no comparable necessity for fixed accuracy.

The simultaneous construction has an explicit sufficient threshold of 30,000 for attaining the rank bound. The lower bound on the necessary number is asymptotic.

This separates the number of sites that depend on data from the number of observations used. All designs have the same total k. The [moderate-dimensional evidence](retained/README.md) uses a different family. This result does not imply a large numerical gain at 128 or robustness under noise.

## A family with a linear shift in the inferred arguments

Set $A=.05$, $E=.45$, $B=.541$, $C=3.123$, and define
$$
 \psi_A(t)=1.5t-.625[(t-A)_+^2-(t-E)_+^2],\qquad
 \psi_B(t)=1.5t-1.5(t-B)_+^2 .
$$
Use the increasing real-line extension of A for inversion. Put
$$
 \sigma(t)=\psi_A^{-1}(\psi_B(t)),\qquad D(t)=\sigma(t)-t,\qquad
 \psi_q(t)=\psi_A(t+qD(t)),\quad q\in[0,1].
$$
For a unit e the objective is $f_q(X)=\|X\|^2/2-\psi_q(e^\top X)$. Extend the profiles from $[-1,1]$ by their endpoint slopes. Unlike the [earlier family](continuum.md), we interpolate the **inferred argument** of the value. For any legal site with $t=e^\top X$,
$$
 \psi_A^{-1}(\|X\|^2/2-f_q(X))=t+qD(t). \tag{1}
$$
All profiles are linear through .05. We have $0\le D\le .188$ and $|D'|\le1$. For $t\ge E$, $\psi_A(t)=t+.125$ and
$$
 D(t)=G(t)=.5t-.125-1.5(t-B)_+^2,\qquad \psi_q(t)=\psi_A(t)+qG(t).
$$
Indeed G is positive there by concavity and its endpoint values. For $t\le E$ the displacement is at most .1 since $\sigma'\ge1$ on $[A,E]$.

### Curvature check

All joins are continuously differentiable. On $A<t<23/60$, the points t and $\sigma(t)$ are in A's curved segment. Write $\kappa=1.25$, $u=\psi_A'(t)$, $w=\psi_A'(\sigma(t))$, $r=1.5/w$. Differentiation gives
$$
 -\psi_q''=\kappa(1-q)\left[1-q+q(2r-ur^2/w)\right].
$$
The coefficient of q inside the parentheses $2r-ur^2/w$ lies in $[0,1]$. The upper bound uses $u\ge w$ and $2r-r^2\le1$. The lower bound uses $1.5u\le2w^2$, since $w^2=2.25-3.75(t-A)$ and the affine difference $2w^2-1.5u$ is positive at $23/60$. For $23/60\le t<E$, $\sigma(t)=1.5t-.125$. Thus the magnitude of the nonpositive second derivative is either zero or $1.25(1+.5q)^2\le2.8125$. Beyond E it is either zero or $3q$. The profiles are increasing since both input maps are increasing. This gives the claimed curvature on the whole domain.

The full minimizer is $[1+2.123q]e/(1+3q)$, with scalar argument at least $C/4>E$. Put $J_i=\max_{s\in[0,1]}(\psi_i(s)-s^2/2)$ for a profile i. Then $J_A=.625$, $J_B=.780119625$, and
$$
 J_q=(1-q)J_A+qJ_B-J(q),\qquad J(q)=.096141125\,q(1-q)/(1+3q).
$$
These follow on the common quadratic tails at the full optima. No linear interpolation of the loss at smaller arguments is assumed.

## Projected losses

For a projected vector l, $P=\|l\|^2$, put
$$
 F_q(X,l)=J_q+\|X\|^2/2-\psi_q(l^\top X),\qquad
 M(P)=\min_{\|X\|\le1}F_0(X,l),\qquad
 M_d=\mathbb E M(P_k)
$$
where $P_k\sim{\rm Beta}(k/2,(d-k)/2)$. The A action $T(l)$ clips l to the unit ball first, then multiplies it by
$$
 \min(1.5,\max(1,1.5625/(1+1.25P)))
$$
with P taken after clipping. Direct differentiation on the three segments shows T is $1.5$-Lipschitz. For $P\ge E$ in the ball it is l. For $P\le E$ its norm is at most $\sqrt E$ since the radial length increases up to E. A uniform e and exact fresh inner products lower-bound every strategy by $M_d$. Indeed, after each query the remaining orientation is conditionally uniform given the projected coordinates. Pad dependent sites up to k. Jensen in the unobserved orientation gives the projected loss and the beta law is independent of the choice of fresh axes.

For P near .5 the gradient of $F_q$ at l is $-q l/2$. Define $K(P)=.280119625-P/2$. Strong convexity gives
$$
 F_q(X,l)-M(P)\ge qK(P)-J(q)
      +\tfrac12\|X-l\|^2-\tfrac q2\langle l,X-l\rangle . \tag{2}
$$
The last two terms are at least $-Pq^2/8$. At $q=1$ we will also use the sharper
$$
 \min_X F_1(X,l)-M(P)=C^2(1-P)/(8(1+3P))-(1-P)/2
 =-.006171775+o(1)\quad(P\to.5). \tag{3}
$$
On all arguments $|F_q-F_0|\le 2q$ by the slope and displacement bounds. These formulas use the new A profile.

## Two successive readings suffice

Use a private Haar k-frame. Read $.05$ times the first $k-2$ axes. This gives the exact pilot projection $U=mu$, with $u$ unit in the pilot span, $p=m^2$. Use an arbitrary pilot unit at zero. Let v and w be the remaining axes, with true coordinates g and z, and $l=U+gv+zw$.

* If $p\notin[.49,.51]$, use $.05v,.05w$ and return $T(l)$.
* Otherwise read $.8u+.6v$. Decode the scalar argument by (1), subtract $.8m$ and divide by .6 to get $\hat g$. If $|\hat g|\le.06$, read $.05w$ for z and return $T(U+\hat g v+z w)$.
* If $|\hat g|>.06$, read $.97u+.04w$. Decode the second argument, subtract $a=.97m$ and divide by .04 to get $\hat z$. When $|\hat z|\le.75$ return $T(U+\hat g v+\hat z w)$. Otherwise estimate q as $\hat q=\operatorname{clip}_{[0,1]}(.04\hat z/D(a))$ and return
$$
 m\frac{1+2.123\hat q}{1+3p\hat q}\,u .
$$

All sites and outputs are feasible. At $q=0$ the decoded coordinates are exact and $|z|\le\sqrt{.51}<.75$ whenever the mixed second site is used. Thus the A risk equals $M_d$ exactly.

At $p=.5,g=z=0$, the first displacement is $\hat g=q D(.8/\sqrt2)/.6$ with coefficient between .261 and .262. Consequently on some fixed neighborhood the first mixed reading can skip the second mixed site only for $q\le.24$, and triggers it only for $q\ge.22$. In the first case, at the center the excess divided by q for $q>0$ is at most
$$
 .030119625-.096141125(1-q)/(1+3q)+.262^2 q/2<-.003 .
$$
This remains strictly negative on a fixed neighborhood, uniformly down to zero, since the displacement is q times a bounded continuous function and all relevant A arguments are on the affine tail. In the second case $.22D(.97/\sqrt2)/.04>1$, so the decoded second coordinate exceeds .75 uniformly near the center. There $\hat q=q$ at the center. The [quadratic completion](exact_two.md) applies unchanged at the resulting lengths because all axial arguments at the center exceed E. It gives excess at most $-.006q$ at the center. Compactness of $q\in[.22,1]$ again supplies a fixed neighborhood.

Everywhere the excess is at most a fixed constant times q. This follows from (1), Lipschitz T and $|F_q-F_0|\le2q$ for decoded A outputs. If the other branch is used then $q(.188/.04)\ge .75-\sqrt{.51}>0$, so bounded loss suffices. For a fixed e the probability of missing the neighborhood tends to zero by Haar concentration. The expected excess is therefore strictly negative for every positive q, uniformly in the sense of a constant times q, for all sufficiently large d.

### A single responsive value is exponentially close

Use $k-1$ linear pilots instead. On the same central p window read $.8u+.6v$, and use exactly the same first test. If it does not trigger, return $T(U+\hat g v)$. If it triggers, estimate q by clipping $.6\hat g/D(.8m)$ and use the displayed length along u. Outside the window read $.05v$ and return the A projected optimum. The two central inequalities just proved still hold on a small fixed neighborhood of $p=.5,g=0$. Away from that neighborhood use the bounded loss and the exponentially small beta and spherical tails. This proves the upper bound on excess. The exact sequential rule uses the second fresh direction to recover the A optimum even on false triggers.

## Why a short simultaneous last batch cannot attain this risk

Let $j\le\lfloor d/8\rfloor$ and suppose a policy has risk at most $M_d+e^{-10d}$. It suffices to consider $j=\lfloor d/8\rfloor$, since any fewer responsive sites are included by committing to some last sites before the pilot replies. Put $\beta=1/8$. Draw uniform e, fix the private tape for the conditional arguments, and pad the first $k-j$ sites to a $(k-j)$-plane. Let U be its projection of e. On the event that all pilots have arguments at most .05, every profile gives the same transcript. Call such pilots regular if also $|\|U\|^2-(k-j)/d|\le d^{-1/4}$. Their probability tends uniformly to one by the cap bound and beta variance.

Choose orthonormal coordinates for the new part of the final batch, padding to j axes. Write g for their true coordinates, $l=(U,g)$, $P=\|l\|^2$. On regular pilots all last arguments are $a+Bg$ for a fixed vector a and square matrix B of fresh coefficients. The matrix B in this section is unrelated to the profile endpoint B. At each q we apply Jensen over the remaining orientation conditional on the tape, pilot projection and fresh coordinates, including on irregular pilots. Thus every comparison below is for the projected loss. Padding bases may always be chosen measurably by scanning the standard axes in order. At A the expected nonnegative excess over $M(P)$ is at most $e^{-10d}$, so
$$
 \mathbb E\|X_0-T(l)\|^2\le2e^{-10d}. \tag{4}
$$
Singular matrices on regular pilots have probability $o(1)$. Indeed the A reports then preserve reflection symmetry in at least one fresh null direction. The component of $T(l)$ in that direction has conditional mean zero given the reports, and conditional second moment averaged over g at least $(1-\|U\|^2)/(d-k+j)$ since T expands a true projection. Apply (4).

With B invertible, conditional on regular pilots and U, the entire remaining transcript is equivalent to
$$
 Z=g+q h(g),\qquad h(g)=B^{-1}D(a+Bg). \tag{5}
$$
The D acts coordinatewise. Giving U for analysis neither varies it across profiles nor changes the learner's action on coincident transcripts.

### Very large displacements

No lower bound on a singular value of B is imposed. To control this case let $q$ be uniform on $[\epsilon,2\epsilon]$ with $\epsilon=e^{-2d}$. Uniformly the A loss of the actual output on this mixture has expected excess at most $e^{-10d}+4\epsilon$ over $M_d$, by the pointwise profile comparison. Thus the expected squared error for $T(l)$ is $O(\epsilon)$. It also bounds the mean squared error of estimating g up to a fixed factor. Indeed the radial length of T on the true ball has derivative bounded below by a positive constant on every smooth piece, since $1-1.25P\ge .4375$ on its middle piece. Its inverse on the ball is Lipschitz. Apply that inverse to the output and take the fresh components.

Now use the [bounded tangent-field estimate](tangent.md) conditional on each regular pilot with B invertible. It lower-bounds this squared error by
$$
 \Pr(\epsilon\|h(g)\|\ge H_j\mid U,\mathrm{tape})^3/(432 C_j^2),
 \quad H_j=(3/2)^j(8e)^{j-1},\quad C_j^2\le d^{O(1)}4^j.
$$
Here $1-\|U\|^2>1/4$ and the remaining ambient dimension is $d-k+j$. Jensen over the records gives probability $o(1)$ of $\|h\|>e^{3d}$ on regular invertible records. This step excludes information hidden in arbitrarily ill-conditioned systems. It uses the impossibility of uniformly estimating g when an unknown tiny change of profile causes a very large displacement.

### Transfer of the exact A action

Restrict to the preceding good records and $|\|g\|^2-\beta|\le d^{-1/4}$. This event has probability $1-o(1)$ independently of q. It gives $P=.5+o(1)$. Put $H=\|h\|$ and $c=\langle g,h\rangle$. For each record use the interval of q starting at zero on which
$$
 P'=P+2qc+q^2 H^2\le .99 .
$$
Call it the compatible interval. On it (5) is the exact A transcript at $g'=g+qh$. The g density in the fresh coordinates is proportional to $(1-\|U\|^2-\|g\|^2)^{(d-k-2)/2}$. Its ratio at g to that at $g'$ is at most $100^{(d-k-2)/2}$. The map (5) is injective. Its Jacobian determinant is $\prod_i(1+qD'(a_i+(Bg)_i))\ge .123^j$ by the signal slopes. Hence a change of variables in (4) bounds the expected squared discrepancy from $T(U,g')$ on compatible records by
$$
 2e^{-10d}100^{(d-k-2)/2}(.123)^{-j}\le e^{-8d}
$$
for large d. This holds at each q, with no continuity assumption on the decision rule. In computing compatible losses we can substitute this A action at mean cost $O(e^{-4d})$ by Lipschitz continuity. Restrict (4) directly to the identical pilot records before changing variables. This avoids magnifying the probability of pilot hits.

### Integrated contradiction

Integrate the excess relative to $M(P)$ against
$$
 \mathbf1_{[e^{-4d},1]}(q)\,dq/q+\tfrac12\delta_1(dq).
$$
The risk assumption gives an upper bound $(4d+1/2)e^{-10d}$. The removed records contribute at worst $-o(1)$ by the uniform $-2q$ lower bound. The compatible substitution costs $o(1)$ even after integration. On all retained records the baseline in (2) integrates against the continuous part to
$$
 I+o(1),\quad I=.030119625-.096141125[(4/9)\log 4-1/3]>.0029 .
$$
Write $w=\|g\|=\sqrt{1/8}+o(1)$. For the compatible A action, the last two terms of (2) are
$$
 \tfrac12 q^2(H^2-c)
$$
whenever $P'\ge E$. If $P'<E$, the action has norm at most $\sqrt E<\sqrt P$, so those terms are nonnegative. When $c\ge0$ the latter case never arises.

**No exit.** If all q are compatible, $H^2-c\ge-w^2/4$. The integral including the atom is bounded below by
$$
 I-\beta/16+\tfrac12(.030119625-\beta/8)-o(1)>.002 .
$$
This also covers $c<0$.

**Exit with nonnegative c.** Let Q be the right endpoint before 1 and $R=QH$. Since $P'=.99$ at Q,
$$
 R\ge R_0-o(1),\quad R_0=\sqrt{.49+\beta}-\sqrt\beta .
$$
In particular $Q\ge(R_0-o(1))e^{-3d}$, so the discarded tiny interval costs $o(1)$ even with squared H. Integrating the two final terms through Q yields at least $(R^2-QwR)/4-o(1)$. Beyond Q, charge $-Pq^2/8$ from (2) and use (3) at the atom. Completing the square in Q gives a total lower bound
$$
 I+\frac{R^2-QwR}{4}-\frac{1-Q^2}{32}-.003086-o(1)
 \ \ge\ I+\left(\tfrac14-\tfrac\beta2\right)R_0^2-\tfrac1{32}-.003086-o(1)>.003 .
$$
In the square completion the coefficient of $Q^2$ is $1/32$, so the subtracted term is $w^2R^2/2$.

**Exit with negative c.** The correction is nonnegative before Q. On $[Q/2,Q]$ one has $qH^2+c\ge0$ by $Q^2H^2+2Qc=.99-P>0$. Scaling $l'=(U,g')$ outwards to $T(l')$ cannot decrease its squared distance from l since $\langle l'-l,l'\rangle=q^2H^2+qc\ge0$. Also $\langle l,T(l')-l\rangle\le0$, using the norm bound when $P'<E$ and $qc<0$ otherwise. The compatible correction therefore integrates to at least $3R^2/16$ on this half interval alone, with $R^2\ge .49-o(1)$. This more than covers the remaining $1/32+.003086+o(1)$ cost.

All cases give a strictly positive integrated lower bound. This contradicts the risk upper bound. The constants do not depend on the design, proving the stated lower bound for the infimum.
## Relation to nearby questions

[Diakonikolas and Guzmán](https://jmlr.org/papers/v21/19-771.html) study how many parallel rounds a local oracle requires to reach a prescribed optimization accuracy over broad classes. Here we keep the total number of values fixed and count how many sites may depend on the initial batch to attain an exact finite-budget minimax benchmark. [Work on randomized recovery of ridge functions](https://www.sciencedirect.com/science/article/pii/S0885064X20300649) concerns uniform approximation on the hypercube. The payoff here is the clean objective gap of one decision on a Euclidean ball. These comparisons do not establish priority.
