# One value can be much less useful than two

Use the [profile model and limiting criterion](criterion.md) at $0<\alpha<1$, $k/d\to\alpha$, $c\to0$. Let $\Delta=B(\alpha)-A(\alpha)>0$ be the improvement available to an unrestricted adaptive method over a private batch. Count j responsive values by requiring that the first $k-j$ sites be chosen without any paid reports. Private randomization is allowed. In the two-value upper bound even the last two sites can be chosen together.

* One responsive value always recovers at least $3\Delta^3/32768$ in the limit. A compact **convex** collection of profiles can limit every one-value strategy to $O(\Delta^3)$. Here the order refers to families with $\Delta\downarrow0$ after taking the large-d limit.
* Two responsive values recover at least a fraction $1-(1-1/\sqrt{1+3\alpha})^2$ of $\Delta$. At half budget this is **86.49%** to two decimal places. This is a guarantee for one simple policy. We do not claim an optimal two-value constant.

The distinction concerns an entire family known to the algorithm. A well-separated pair of profiles can often be handled with one value, as in the finite example (archived path `noise.md`).

## Reduction to the final scalar action

Use the projected-direction pilot from the [criterion](criterion.md) on $k-j$ sites. Its alignment with e converges to $a=\sqrt\alpha$ uniformly in probability across allowed profiles, orientations and error laws. A finite set of proposed lengths therefore has limiting reported values $F(s)=s^2/2-\psi(as)$. The loss is $L(s)=F(s)+J_\psi(1)$. It is 1-strongly convex with $K=1+3\alpha$ Lipschitz derivative. Write $s_0$ for the unique minimizer of the worst loss over profiles. For every profile
$$
 L(s_0)\le B,\qquad \min_s L(s)\le A .
$$
An active profile with positive derivative and another with negative derivative exist when $\Delta>0$. Both must improve by at least $\Delta$ along their preferred directions. Because $|F'|\le4$ and $F'(s)\le s$, this gives $\min(s_0,1-s_0)\ge\Delta/4$ and $\Delta\le1/2$. The slope bound uses $h\le4$ from feasibility and smoothness.

## One randomized measurement

Choose $\sigma\in\{-1,1\}$ pointing to the longer side of $s_0$. Set $t=\sqrt\Delta/4$. Flip a fair bit i and take one value at $s_0+i\sigma t$. Use
$$
 G=(2i-1)\frac{2\sigma}{t}F(s_0+i\sigma t),\qquad
 s_{\rm out}=s_0-\eta G,\qquad \eta=\Delta^2/4096 .
$$
Use the actual report in the implementation and clip the final length to the interval. In the limiting calculation $|G|\le32/\sqrt\Delta$ since $|F|\le4$ on the ray and $F(0)=0$. The proposed step fits within $\Delta/4$. The expectation of G is the one-sided secant slope. With $g=F'(s_0)$ its bias is at most $2t$. Thus
$$
 g\,E G\ge g^2/2-\Delta/8
       \ge L(s_0)-A-\Delta/8 .
$$
The second inequality follows by minimizing the strong-convexity lower quadratic. Smoothness charges $2\eta^2E G^2\le\eta\Delta/2$. Hence
$$
 E L(s_{\rm out})\le(1-\eta)L(s_0)+\eta A+5\eta\Delta/8
 \le B-3\Delta^3/32768.
$$
At each fixed positive $\Delta$ the perturbation due to pilot error and reactive reports vanishes uniformly. The discrete response position is selected by the private coin.

## Two readings and a bounded step

Approximate $g$ by a central difference at $s_0\pm t_d$ where $t_d\to0$ and $\delta/t_d\to0$. The two sites are in the interval for large d. Conditional on the pilot direction, the derivative is approximated with error at most $2t_d+\delta/t_d$. Its difference from the limiting scalar derivative also vanishes by smoothness and alignment. Set $b=\sqrt{2\Delta}$ and $w=1-1/\sqrt K$. Move downhill by
$$
 \tau=\min(|g|,b)/\sqrt K
$$
and clip to the feasible interval. This signed step is continuous in g. The proof below uses the limiting derivative.

If the step crosses the minimizer, the optimum is either the clipped endpoint itself or an interior point at distance at least $|g|/K$. In the latter case the residual gap to the optimum is at most $K(\tau-|g|/K)^2/2\le\Delta w^2$.

If still descending at the new point with speed $v\le bw$, strong convexity gives remaining loss at most $v^2/2\le\Delta w^2$ above the optimum. Otherwise $|g|\ge v+\tau$ implies $|g|\ge b$, and the step had length $b/\sqrt K$. The decrease was at least
$$
 v\tau+\tau^2/2\ge(1-w^2)\Delta.
$$
A step that stops at the constrained minimizer already attains the optimum. In all cases the loss is at most $A+w^2\Delta$. The truncation by b uses the size of the available advantage. A fixed step multiplier $2/(K+1)$ alone has a weaker general contraction guarantee.

## A family in which one measurement has only cubic value

Here $\alpha=1/2$, $h=1$ and the common linear radius is .1. Put
$$
 \psi_0(t)=t-\tfrac12(t-.1)_+^2,\quad
 \beta(z)=.1z(1-z^2)_+^2,\quad x=1.1/3,\quad y=.55 .
$$
Let H be zero through .15, one from .25 onward and $3v^2-2v^3$ between, $v=(t-.15)/.10$. For $0<r<.05$, use the family
$$
 \psi_{\theta,\eta}(t)=\psi_0(t)+\eta H(t)
 +\theta r^2\left[\beta((t-x)/r)+\beta((t-y)/r)\right],
 \quad |\theta|\le1,\quad |\eta|\le a_0=10^{-4}.
$$
The three derivative perturbations have disjoint supports. The background transition has second derivative bounded in magnitude by .06 after scaling and $|\beta''|\le.8$ almost everywhere. On their supports $\psi_0''=-1$, so concavity and the 3-Lipschitz slope condition hold. The derivative stays positive. The compact rectangle gives a convex family.

At projected fraction $1/2$ and full fraction 1 the unperturbed maximizing axial arguments are x and y respectively. Both lie in the constant part of H. Define
$$
 D_j(\theta)=\max_z\{\theta\beta(z)-jz^2/2\},\qquad j=2,3 .
$$
The respective perturbed maxima change by $\eta+r^2D_3(\theta)$ and $\eta+r^2D_2(\theta)$. These are exact because the local stationary points remain within their disjoint bump supports and global strict concavity holds. The maximizers have $|z|\le.1/j$ by the derivative bound. The functions $D_j$ are even. For positive $\theta$ the maximizer for 2 is at least the maximizer for 3, and $\beta$ increases on their range. Differentiating each optimum shows $D_2-D_3$ is nondecreasing on $[0,1]$.

Let $B_0$ be the unperturbed gap at $s_0=x/\sqrt\alpha$. The two endpoint signs have equal gaps and opposite derivatives there, so
$$
 B=B_0+r^2D_2(1),\qquad
 A=B_0+r^2[D_2(1)-D_3(1)],\qquad \Delta=r^2D_3(1).
$$
The vertical change $\eta$ cancels from the gap there.

For the lower bound use a fair hidden sign $\theta=\pm1$, independent uniform orientation, and a hidden $\eta$ with density $a_0^{-1}\cos^2(\pi\eta/(2a_0))$ on $[-a_0,a_0]$. Use zero offset and exact reports. With probability tending to one all first $k-1$ sites miss the nonlinear region by the spherical cap bound. Pad their span to rank $k-1$ and grant the projection of e. Add the single responsive site's new direction to give a rank-k projection, padding if needed. Its coordinate, conditional on the first projection, has the ordinary fresh spherical law since on the no-hit event this direction is chosen independently of the sign and background. Grant this new coordinate too. The remaining direction is conditionally symmetric, so conditional optimal actions lie along the observed projection. The squared length tends to $\alpha$ and replacing it by $\alpha$ changes the bounded Lipschitz loss by $o(1)$. These statements can equivalently be coupled to the linear pilot on every tape, charging the exceptional hit event by its probability times 8.

Given all such projections, the final report has no sign information off the bumps. On either bump H is one. The two possible densities are translations of the background by opposite amounts of magnitude at most $r^2\|\beta\|_\infty$. With densities p and q and posterior sign mean m,
$$
 E m^2=\tfrac12\int (p-q)^2/(p+q)
 \le\int(\sqrt p-\sqrt q)^2
 \le \pi^2r^4\|\beta\|_\infty^2/a_0^2 .
$$
The last bound follows from the square root density's derivative norm $\pi/(2a_0)$ in $L^2$ and the fundamental theorem of calculus for translations. This estimate holds conditionally at every privately chosen query.

At the limiting saddle length all possible losses remain B, while the conditional mean derivative is $-\sqrt\alpha\,r\beta'(0)m$. Strong convexity bounds the potential improvement by half the squared mean derivative. Averaging gives $O(r^6)=O(\Delta^3)$. This matches the exponent of the one-value policy. The construction uses two local slope changes and an unknown vertical change, which disappears from the regret yet obscures a single measurement.

### A finite version of the one-value obstruction

Condition on the tape and the initial padded projection in the coupled linear pilot. Conditional on these, the direction added for the final site is independent of the residual orientation and hidden profile. Granting its coordinate makes the report depend only on the granted data and hidden profile, so the residual is still uniform after the report. For the endpoint prior all prior-supported losses at $s_0$ equal B.

For $k=\lfloor d/2\rfloor$, write P for the squared length in this enhanced k-plane and $s_P$ for the length optimal for the unperturbed profile at P. Use this action as a reference before conditioning on the last response. Since P is independent of the hidden parameters, its expected loss is
$$
 J_{\psi_0}(1)+r^2D_2(1)-E J_{\psi_0}(P)\ge B
$$
by concavity. At $t=\sqrt P\,s_P$, the derivative of its posterior loss in length is
$$
 -\sqrt P\left[\bar\eta H'(t)+ r m\sum_{v\in\{x,y\}}\beta'((t-v)/r)\right],
$$
where $\bar\eta$ is the posterior nuisance mean. The three supports are disjoint. For $P\ge.1$, $t=1.1P/(1+P)$, so $H'(t)\ne0$ requires $P<5/17$. With $|H'|\le15$, $|\beta'|\le.1$ and the conditional shift bound, every such one-responsive-value policy has risk at least
$$
 B-\frac{\alpha}{2}(.1)^2 r^2\frac{\pi^2r^4\|\beta\|_\infty^2}{a_0^2}
 -\frac5{34}(15a_0)^2\Pr(P<5/17)
 -16(k-1)\Pr(Z_d>.1).
$$
Use zero errors for this lower bound. The last two terms decay exponentially for this fixed family. At small d the displayed bound can be vacuous.

Value-only routines (archived path `responsive.py`) include the randomized single query, the two-value step and identification for a known pair.
