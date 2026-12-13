# One extra direction beats an oracle on aligned quadratics

At half budget, the second discarded block mean costs a direction. On the
family below that cost exceeds the value of choosing the best possible
coefficients in the remaining random span. This holds even if an oracle
supplies the entire objective after the directions are drawn.

## Theorem and scope

Fix even $d\ge8$, $k=d/2$, a unit vector $e$ chosen before the private
randomness, and $\lambda,\mu\in[1,4]$. Write
$$
 H=\mu I+(\lambda-\mu)ee^\top,\quad
 f(x)=f(0)-e^\top x+\tfrac12 x^\top Hx,\quad
 m=\lambda+\mu,\quad s=(\lambda-\mu)/m .
$$
The minimizer is $u=e/\lambda$ and the initial gap is $1/(2\lambda)$.
Let $R=k-1$, $r=k-2$. Consider any output $Y$ lying in a Haar random
linear subspace of dimension $r$, or in a subspace contained in such a
plane. Only the marginal law of the containing plane for this fixed
objective is required. The coefficients can depend arbitrarily on all
directions, values and errors.

For a Haar rank-$R$ projector $P$, set $X_*=(2/m)Pe$. Then
$$
 \mathbb E[f(Y)-f(X_*)]\ \ge\ \frac{b_d(s)}{dm},
 \qquad
 b_d(s)=
 \begin{cases}
  1,&s\le0,\\
  1-s(1+s)\left[1-\dfrac{6(1-s^2)}{d+2}\right],&s>0 .
 \end{cases}
$$
For $0<s\le3/5$, $b_d(s)\ge .04+3.6864/(d+2)$. The two methods need
no coupling. Below, $X_*$ is replaced by an actual $k$-call fixed
estimator with finite radius and bounded adaptive errors.

The centered blocks in [split.feedback](split.py) and
[recursive.recursive](recursive.py) with $B\ge2$ satisfy the span
condition in real arithmetic. With predetermined block sizes, each
centered span is Haar in the complement of the earlier centered spans.
Their sum is Haar of rank $k-B$ and may be extended by fresh Haar
directions to rank $r$. The updates lie in this sum, including after
radial clipping. This argument also covers changes to centers, steps or
radii that preserve the span condition. There is no bound here on
methods whose outputs escape the containing Haar plane. The fixed step uses
the common sum $m$ as a design parameter. In particular one step $.40$
works for both $(\lambda,\mu)=(4,1),(1,4)$. This comparison does not
establish a minimax ordering over all objectives or all adaptive designs.

## Proof by optimizing over the entire smaller span

For a Haar rank-$j$ projector $D$, $S_j=\|De\|^2$ has law
$\operatorname{Beta}(j/2,(d-j)/2)$ by the normalized Gaussian
representation of the uniform sphere. The improvement $f(0)-f(tDe)$
is $t S_j-t^2 S_j(\mu+(\lambda-\mu)S_j)/2$.
At $j=R$, $\mathbb E S_R=R/d$ and
$\mathbb E S_R^2/\mathbb E S_R=(R+2)/(d+2)=1/2$.
Hence $t=2/m$ maximizes the mean improvement among constant steps and
gives $I_* = R/(dm)$. Its norm bound is $t\le1$.

For $j=r$, write $S=S_r$. The minimizer in the entire plane is
$De/(\mu+(\lambda-\mu)S)$, since the restricted Hessian acts on $De$
by this eigenvalue. It is feasible because the denominator is at least
one. Its expected improvement is
$$
 I_{\rm or}=\tfrac12\mathbb E\frac{S}{\mu+(\lambda-\mu)S},
 \qquad S\sim\operatorname{Beta}(d/4-1,d/4+1).
$$
Weighting this law by $S/\mathbb E S$ gives
$\operatorname{Beta}(d/4,d/4+1)$. Equivalently take
$Z\sim\operatorname{Beta}(d/4,d/4)$ and weight its law by $2(1-Z)$.
For $W=2Z-1$, symmetry about zero gives
$$
 \frac{dm}{r}I_{\rm or}
 =\mathbb E\frac{1-W}{1+sW}
 =\mathbb E\frac{1+sW^2}{1-s^2W^2}
 =1+s(1+s)\mathbb E\frac{W^2}{1-s^2W^2}.
$$
For $s\le0$ the final correction is nonpositive. For all $s$ use
$W^2\sim\operatorname{Beta}(1/2,d/4)$, so
$\mathbb E W^2=2/(d+2)$ and
$\mathbb E[W^2/(1-W^2)]=2/(d-4)$. Consequently
$$
 \frac{2}{d+2}\le
 \mathbb E\frac{W^2}{1-s^2W^2}
 \le \mathbb E W^2+s^2\mathbb E\frac{W^4}{1-W^2}
 =\frac{2}{d+2}+\frac{12s^2}{(d-4)(d+2)} .
$$
Multiplying by $r=(d-4)/2$ proves the bound on
$dm(I_*-I_{\rm or})$ since $R-r=1$. In particular this scaled
difference tends to $1-s(1+s)$, with minimum $.04$ in the stated
range. The loss of a direction remains decisive even in the limit
after scaling by $d$.

## Finite radius, clipping and reactive errors

The initial report is zero with $|f(0)|\le c/\sqrt d$. Draw a Haar
$d\times k$ orthonormal frame $V$, use the $k$ queries $hv_j$ for
$0<h\le1$, and let $y_j=f(hv_j)+\xi_j$, $|\xi_j|\le c/\sqrt d$.
The errors may depend on observed queries. Set
$$
 C=I-\mathbf1\mathbf1^\top/k,\qquad P=VCV^\top,\qquad
 X=\operatorname{clip}_1(-tVCy/h),\qquad t=2/m ,
$$
where clipping denotes Euclidean projection onto the unit ball.
Since $C$ has rank $R$ and $V$ is rotation invariant, $P$ has the
required Haar law.
The initial reading is unused. With zero subsequent errors the raw
output is $X_*+t\epsilon$, where
$$
 \epsilon=-\tfrac12 h(\lambda-\mu)VCb,\qquad b_j=(v_j^\top e)^2 .
$$
Since $\|b\|\le\sum_j b_j\le1$, the raw norm is at most
$(2+h|\lambda-\mu|)/m\le1$. This verifies the clean cap even near
$\lambda=\mu=1$. Under $V\mapsto -V$ the perturbation reverses and
$X_*$ stays fixed. Hence the mean gap increment is
$t^2\mathbb E\|\epsilon\|_H^2/2$. Spherical fourth moments give
$\mathbb E b_i^2=3/[d(d+2)]$ and
$\mathbb E b_i b_j=1/[d(d+2)]$ for $i\ne j$, so
$\mathbb E\|Cb\|^2=2R/[d(d+2)]$.
Writing $L=\max(\lambda,\mu)$, the clean fixed penalty multiplied by
$dm$ is at most
$$
 F=\frac{L(\lambda-\mu)^2}{m}\frac{h^2R}{d+2}
 \le 7.2 h^2 R/(d+2).
$$
For $h=1/d$, $F\le 3.6(d-2)/[d^2(d+2)]\le .03375$ since the bound
decreases for $d\ge8$. Thus the clean finite-radius method strictly
beats the oracle in every stated dimension.

For noisy readings use the same frame to compare $X$ with its clean
version. Euclidean nonexpansiveness of clipping and $k=d/2$ bound
the displacement in $H$-norm by $N=t\sqrt{L/2}\,c/h$.
Whenever $F\le R$, the clean expected gap is at most the initial
$1/(2\lambda)$. Writing $X_0$ for the clean output, expanding the gap
and applying Cauchy–Schwarz bounds the extra expected gap by
$N\sqrt{2\mathbb E[f(X_0)-f(u)]}+N^2/2\le N/\sqrt\lambda+N^2/2$
without independence.
In total,
$$
 dm\,\mathbb E[f(Y)-f(X)]\ \ge
 b_d(s)-F-d\sqrt{2L/\lambda}\,c/h-d(L/m)(c/h)^2 .
$$

* Uniformly for even $d\ge8$, choose $h=.05$, $c\le .001/d$.
  Then $F\le .009$, $dc/h\le .02$ and $L/m\le .8$. The three
  deductions sum to less than $.03733$ for $s>0$ and $.06561$
  for $s\le0$, below the respective margins $.04$ and $1$.
* At $d=128$, $h=.10$, $c\le10^{-5}$, the existing $.40$ fixed
  control in [finite_moments.md](finite_moments.md) works for both
  spikes with $m=5$. Here $F\le 7.2(.10)^2(63/130)$.
  For the high spike the total deductions are below $.053$ against
  $b_{128}(.6)>.06835$. For the low spike they are below $.07110$
  against $1$. Dividing by $640$, the expected advantages over
  the span oracle exceed $.0000239$ and $.00145$ respectively.
  These inequalities concern expected gaps and impose no pathwise
  ordering of the realized gaps.
