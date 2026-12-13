# A private batch with a prescribed chance of worsening the origin

[Model](README.md) · [Every-run safety](safety.md) · [Batch optimum](batch.md) · [Code](confidence.py) · [Checks](confidence.log)

Keep $k=\lfloor d/2\rfloor$, $\delta=c/\sqrt d$ and the initial report zero. Require
$$
 \Pr\{f(X)>f(0)\}\le p
$$
for each fixed admissible objective and each causal error rule. This refers to the clean values. Write $\ell=\log(1/p)$. The constrained minimax worst expected gap for one private batch satisfies
$$
 \boxed{V_B(p)=1.04+o(1)\quad
 \text{if }d\to\infty,\quad c\to0,\quad c^2\ell/d\to0.}
$$
The upper bound is $1.04+O(d^{-1}+\sqrt c+c\sqrt{\ell/d})$. At $c=0$ even $p=0$ is allowed. The [unrestricted batch lower bound](batch.md) gives the matching limit. For example, $c=d^{-1/4}$ and $p=e^{-d^{5/4}}$ give this limit while [safety on every run](safety.md) forces the gap to 2.

At the larger scale $\ell\le\rho^2d/c^2$ with $0<\rho\le0.006$ fixed and $c\to0$, the limiting upper bound is $1.04+3.734\rho+11.52\rho^2$. This is below 1.04375 at $\rho=0.001$. These bounds concern a batch with no validation query.

## 1. What the batch can certify

Let $g=-\nabla f(0)/4$. Draw a Haar frame $Q$ of $k$ columns. Query $hQ_i$ for $0<h\le1$. At positive noise and $k\ge2$, center the readings with $C=I-\mathbf1\mathbf1^\top/k$ and set
$$
 P=QCQ^\top,\qquad z=-QCY/(4h),\qquad a=Pg,\qquad s=(k-1)/d.
$$
For $L\ge0$ define
$$
 A_L=\frac38\min\left\{\frac{\sqrt k}{2},
      \sqrt{\frac{k}{d-1}}+\sqrt{\frac{8L}{d-2}}\right\},
 \quad B=\frac c4\sqrt{k/d},\qquad R_L=A_L h+B/h.
$$
Then, with $D=R_0$ and $R=R_\ell$,
$$
 (\mathbb E\|z-a\|^2)^{1/2}\le D,\qquad
 \Pr\{\|z-a\|>R_L\}\le e^{-L}. \tag{1}
$$
The cap $3\sqrt k/16$ works deterministically, including at $L=\infty$.

To prove this, normalize the clean Taylor remainder by
$$
 r(v)=\frac{f(hv)-f(0)-h\nabla f(0)^\top v-5h^2\|v\|^2/4}{3h^2/2}.
$$
Its gradient is 1-Lipschitz and zero at zero, since subtracting the middle curvature leaves Hessian between $-3I/2$ and $3I/2$ (equivalently, mollify first). On the unit ball $|r|\le1/2$ and r is 1-Lipschitz. The clean error norm is $3hF/8$ for
$$
 F(Q)=\|C(r(Q_i))_{i=1}^k\|.
$$
By [spherical Poincaré](bounds.md#center-the-readings-to-cancel-a-common-unknown-offset), $\mathbb E F^2\le k/(d-1)$ after subtracting the common population mean. Also $F\le\sqrt k/2$ and $|F(Q)-F(Q')|\le\|Q-Q'\|_{\rm HS}$ by contraction and the columnwise Lipschitz bound.

Since $k<d$, Q has the same law as the first k columns of a Haar matrix in $SO(d)$, where the final unused column can correct the determinant. [Meckes, Theorems 5.16 and 5.17, p. 159](https://case.edu/artsci/math/esmeckes/Haar_book.pdf#page=159) give the log-Sobolev constant $4/(d-2)$ and a general product tail bound with denominator 24. For this single group the [one-sided Herbst argument in Theorem 5.5, pp. 141–142](https://case.edu/artsci/math/esmeckes/Haar_book.pdf#page=141) gives the smaller denominator 8. Indeed
$$
 \log\mathbb E e^{t(F-\mathbb E F)}\le2t^2/(d-2),\qquad
 \Pr\{F>\mathbb E F+w\}\le e^{-(d-2)w^2/8}.
$$
This concentration step involves only the fixed clean function. Centering cancels the initial offset. The remaining noise has norm at most $B/h$ even if the errors see the full frame. This proves (1).

A forward variant takes $C=I$, $s=k/d$, $z=Q(5h^2\mathbf1/4-Y)/(4h)$, $A_L=3\sqrt k/16$ and $B=c\sqrt{k/d}/2$. This includes the unknown initial offset in the noise. The estimate is deterministic conditional on the frame and reports, with $\|z-a\|\le D=R$. Use this variant at $k=1$ or $c=0$, taking $h=d^{-2}$ at zero noise.

## 2. Step length from the measured slope

Write
$$
 \theta=\frac{3s}{4+\sqrt{16-12s+9s^2}},\qquad
 \beta=1+\theta,\qquad \kappa=1-\beta/2,\qquad t=\|z\|.
$$
Return zero at $t=0$. Otherwise put $v=z/t$ and return
$$
 X=v\min\{1,\beta t,2(t-r)_+\}.
$$
One may take $r=R$. The code improves this using $w=\|Q^\top v\|_1$ and
$$
 r=\min\{A_\ell h,3hw/16\}+Bw/(h\sqrt k)\le R .
$$
Indeed $Q^\top v$ lies in the range of C. On the clean event used in (1), the clean directional error is bounded both by its norm and by the coordinate cap times w. The noise estimate uses the coordinate cap times w as well. Thus $a^\top v\ge t-r$ on that event, uniformly over admissible errors. Smoothness gives
$$
 f(X)-f(0)\le -4\|X\|a^\top v+2\|X\|^2\le0.
$$
If $A_\ell$ equals the deterministic cap, the probability of worsening the origin is zero. Denote the applicable probability bound by $p_*=0$ in that case and $p_*=p$ otherwise.

## 3. A finite expected-gap bound

Put $J=2[1-s(1-\theta^2)]$. The unguarded point $x_0=\Pi_1(\beta z)$ satisfies
$$
 \mathbb E[f(x_0)-f(u)]\le
 U=J+4\beta(3/4-\theta)\sqrt{s}\,D+2\beta^2D^2. \tag{2}
$$
Use [inequality (2) in the batch proof](batch.md) with $q=u-g$ and $w_0=u-\theta q$. The only output-dependent term after dropping the negative square is $2\|x_0-w_0\|^2$, up to an additive constant. Projection cannot increase this distance. Expand at $\beta a$ and use $z-a\in\operatorname{range}P$ to bound the cross term by $4\beta\sqrt{s}\|\beta g-w_0\|D$. Here $\|\theta u-q\|\le3/4-\theta$ since $q$ is the image of u under a symmetric operator with spectrum in $[0,3/4]$ by integrated curvature. The estimate also follows by mollification. The unperturbed terms sum to at most J.

On every draw the length reduction $b=\|x_0\|-\|X\|$ satisfies
$$
 b\le\beta R,\qquad bt\le R^2/(2-\beta).
$$
For $t\le R$ use $b\le\beta t$. Above R use $b\le[2R-(2-\beta)t]_+$. Convexity along v bounds the lost improvement by $4b(t+\|z-a\|)$ using the derivative at the origin. Also $f(X)-f(0)\le4\|X\|\|z-a\|$ on every draw, and its positive part is at most 6 by smoothness. Thus
$$
 \mathbb E[f(X)-f(u)]\le
 \min\{2+\min(6p_*,4D),\ U+4R^2/(2-\beta)+4\beta RD\}. \tag{3}
$$
Already $h=\min(1,\sqrt{B/A_\ell})$ at positive noise gives the claimed limiting value whenever $c^2\ell/d\to0$.

## 4. Why the confidence cost can be smaller

Set $\tau=1-\sqrt{3(2-J)/8}$, tending to 0.4. If
$$
 R/\kappa+R_{\log d}\le
 \tau\sqrt{(s-\sqrt{\log(d)/d})_+}, \tag{4}
$$
an additional upper bound is
$$
 \max\{J+\min(6p_*,4D,4\beta[\tau\sqrt{s}D+D^2]),\ U+4/d\}. \tag{5}
$$

* For $\|g\|\le\tau$, the [initial-gap bound](bounds.md#a-single-projection-inequality) gives $f(0)-f(u)\le J$. Use $\|X\|\le\beta(\|a\|+\|z-a\|)$ in the adverse-step bound from Section 3.
* For $\|g\|>\tau$, the [Haar projection tail](finite.md#2-a-specific-two-batch-policy) implies $\|a\|$ exceeds the right side of (4) except on a set of probability at most $1/d$. Equation (1) at $L=\log d$ costs at most another $1/d$. On the remaining draws $t\ge R/\kappa$, giving $X=x_0$. Else X lies between zero and $x_0$, so convexity bounds the lost improvement by $f(0)-f(u)\le2$.

For the rate, when $c^2\ell/d\to0$ and $c>0$, take $h=\min(\sqrt c,1/(20A_\ell))$. Then $A_\ell h\le1/20$, $B/h=O(\sqrt c+c\sqrt{\ell/d})=o(1)$ and $R_{\log d}=o(1)$. Condition (4) holds with slack and (5) proves the stated rate.

For the fixed-$\rho$ bound take $B/h=2\rho$. Since $A_\ell B\le(3/16)\rho+o(1)$, we have $A_\ell h\le3/32+o(1)$ and $D,R_{\log d}\to2\rho$. Multiplying (4) by $\kappa$ reduces the limiting check to $3/32+1.4(2\rho)<0.4^2/\sqrt2$. This holds through $\rho=0.006$. Substitution into (5) proves the claim.

## 5. Reproduction

Use **confidence(read, d, c, log_inv_p)** with a fresh private generator, or **plan(d, c, log_inv_p)** to evaluate the bounds without allocating a frame. The code compares the forward and centered variants and tests the radii minimizing R or D, capped at one. It also minimizes D subject to (4), a quadratic interval after multiplication by h, trimming its boundaries by a small numerical margin. All choices precede the queries. For example, $d=262144$, $c=10^{-4}$ and $\ell=26214400$ give an expected gap below 1.04816. Run **python confidence_test.py** with NumPy and assertions enabled to reproduce the [geometry and certificate checks](confidence.log). The theorem assumes real arithmetic. Floating-point checks of the formulas do not estimate rare-event frequencies, and very small probabilities can round to zero in the displayed gap calculation.
