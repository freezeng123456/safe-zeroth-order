# Exact high-dimensional loss of a private batch

[Model](README.md) · [Feedback beats a batch](feedback.md) · [Implementation](split.py) · [Algebra checks](split_check.py)

Let $k/d\to s\in(0,1]$. The sites are in the unit ball and are chosen privately before any new responses. The clean function is fixed before that choice. Continue to use curvature in $[1,4]$ and a minimizer in the unit ball. For exact readings, or for $c=c_d\to0$ in the noise model, the limiting nonadaptive minimax expected gap is
$$
 \boxed{2[1-s(1-\theta^2)]},\qquad
 \theta=\frac{3s}{4+\sqrt{16-12s+9s^2}}. \tag{1}
$$
At $s=1/2$, $\theta=1/5$ and the answer is **1.04**. At $s=1$ a strictly positive gap remains. The same $s=1$ limit applies to $k\ge d$ with $\log k=o(d)$.

## 1. An inequality that keeps the change of curvature

Shift f vertically to have minimum zero for the proof. Define
$$
 g=-\nabla f(0)/4,\quad q=u-g,\quad
 h(x)=2\|x-u\|^2-f(x),\quad R(x)=-\nabla h(x)/4.
$$
The function h is convex with 3-Lipschitz gradient, $h(u)=0$, $\nabla h(u)=0$ and $R(0)=q$. In particular $\|g\|\le\|u\|\le1$. For $0\le t\le1$ put
$$
 C_t=\tfrac43t(2-t),\qquad w=u-tq.
$$
Then
$$
 \frac{f(x)}2\le\|u\|^2-C_t\|q\|^2+\|x\|^2-2w^\top x
       -\tfrac43\|R(x)-tq\|^2. \tag{2}
$$
For a convex 3-smooth function the gap above any tangent is at least the squared gradient difference divided by six. Subtract the tangent and take a gradient step of size $1/3$ to prove this. Apply the inequality first from u to zero. Then from u and zero to x, respectively, obtain
$$
 h(x)/2\ge\tfrac43\|R(x)\|^2,\qquad
 h(x)/2\ge\tfrac43\|q\|^2-2q^\top x+\tfrac43\|R(x)-q\|^2.
$$
Combine with weights $1-t,t$ to get (2).

## 2. The upper bound

Let $s=k/d\le1$ for the finite-dimensional calculation, take $t=\theta$ and $\beta=1+t$. Choose a Haar k-dimensional projector P and return the ball projection of $\beta Pg$. For exact values an orthogonal frame of k forward differences at arbitrarily small radius approximates this decision to arbitrary uniform accuracy. The hats and gradients in this calculation describe limits of legal value-only rules.

Drop the final square in (2). Since $w=(1-t)u+tg$ lies in the unit ball, projecting the proposed point onto that ball can only lower the remaining upper bound. Using $\mathbb E P=sI$ gives
$$
 \frac{\mathbb E f(X)}2\le
 \|u\|^2-C_t\|q\|^2+s(\beta^2\|g\|^2-2\beta w^\top g)
 =(1-C_t)\|u\|^2 .
$$
The cancellation uses $g=u-q$ and $C_t=s(1-t^2)$. This proves a finite-d upper bound at zero error. For $c_d\to0$ use [centered readings](bounds.md), losing one direction. The mean-square perturbation in g is $O(c_d)$ with radius proportional to $\sqrt{c_d}$ when positive. The objective is 8-Lipschitz on the ball. At and above d probes, cap the rank at d.

## 3. A matching hidden direction

Fix the limiting s and corresponding $t=\theta$. Sample an orthonormal pair $e,r$ uniformly, independently of the design. Set
$$
 H=\sqrt{1-t+t^2},\quad
 \lambda=\sqrt{\frac{1-t}{2-t}},\quad \mu=\frac1{\sqrt{2-t}},
 \quad A=\frac{\sqrt{1-t}}H,\quad B=\frac tH,\quad b=\frac{t\sqrt{2-t}}H.
$$
Define $u=Ae+Br$, $v=\lambda e+\mu r$, and let $\eta_d\downarrow0$ with $d\eta_d^2\gg\log(k+1)$. With $a=\eta_d+4b/3$ use
$$
 \phi(y)=\tfrac32[(a-y)_+^2-(\eta_d-y)_+^2],\qquad
 f(x)=2\|x-u\|^2-\phi(v^\top x).
$$
Report the function shifted by $-f(0)$ with no errors. Its curvature is in $[1,4]$. Since $v^\top u=1/(H\sqrt{2-t})>4b/3$ the minimizer is u with value zero before translation for large d. The inequality is equivalent to $C_t<1$. Also $q=bv$ and $g=(1-t)A e$.

With probability $1-o(1)$ all batch sites satisfy $v^\top x\le\eta_d$. Indeed condition on the entire private tape and use the spherical cap bound at each fixed site, then a union bound. In that region the reported value is exactly
$$
 2\|x\|^2-4(1-t)A e^\top x.
$$
It discloses no part of r beyond its orthogonality to e. Simulate this last formula everywhere. This changes expected loss by $o(1)$ uniformly since clean gaps inside the ball are at most 8.

## 4. Why the best response to the simulation has the claimed cost

Reveal $Pe$ for a padded projector of rank $\min(k,d)$ containing all batch sites. It may depend on the private seed, independently of the hidden pair. Conditional on that seed and $Pe$, the means of e and r are $Pe$ and zero. In the simulation the algorithm's output X is measurable from the revealed data. Let
$$
 x_*=\alpha Pe,\qquad \alpha=(1+t)(1-t)A .
$$
This point is in the ball. The elementary sphere projection moments give $\|Pe\|^2\to s$ and $r^\top Pe\to0$ in mean square. Thus
$$
 v^\top x_*\to\lambda\alpha s=(4b/3)(1-t),\qquad
 \phi'(v^\top x_*)\to-4bt.
$$
The convergences also hold in mean. The conditional gradient of the clean objective at $x_*$ has expected norm tending to zero **after taking its conditional mean**, since
$$
 4(\alpha-A)+4bt\lambda=0 .
$$
Convexity and $\|X-x_*\|\le2$ give $\mathbb E f(X)\ge\mathbb E f(x_*)-o(1)$. Finally
$$
 \lim\mathbb E f(x_*)=2(1-2s\alpha A+s\alpha^2)-\tfrac83b^2t^2=2(1-C_t).
$$
This proves (1). The proof uses a distribution on clean objectives only to lower bound the worst fixed objective for each algorithm. The hard family changes with the sampling fraction. For $k\ge d$ the simulated observation can reveal e completely and the same proof still applies for subexponential k.
