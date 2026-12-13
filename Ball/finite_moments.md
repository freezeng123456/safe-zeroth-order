# When two batches beat one on quadratics

For a matched-rank and matched-step comparison, a change of probe center can **hurt at every dimension**. This occurs for a high-curvature signal in an otherwise low-curvature quadratic. Reversing those curvatures makes the change of center valuable even at dimension 128, although the two-batch schedule in `recursive.py` still loses to the fixed method there. A scalar quadratic can show a crossover with **zero** benefit from changing center.

All comparisons below use expectations over private Haar frames for a fixed objective. Positive gain means fixed gap minus candidate gap. The scalar calculations and spike examples are predictions from the formulas, without fitted parameters or sampled objectives.

## Decomposition

Take \(f(x)=\tfrac12(x-u)^TH(x-u)+\mathrm{const}\), \(I\preceq H\preceq4I\), \(g=Hu\). Subtract any expected improvement below from \(u^THu/2\) to recover the expected objective gap. First use exact projected gradients and no clipping. Each block of \(s\) centered readings spans a Haar projector of rank \(s-1\). Thus \(k=\lfloor d/2\rfloor\) calls give fixed rank \(R=k-1\) and two successive orthogonal ranks \(p,q\) with \(r=p+q=k-2\). These ranks describe the implementations. Other methods may retain more information from the same readings.

With \(P,Q\) their projectors and steps \(a,b\) (the code multipliers divided by four), the static split returns \(aPg+bQg\). The shifted split returns
\[
 x=aPg+bQ(g-aHPg).
\]
Let \(t\) be the fixed step, equal to 0.30 for even dimensions, and \(w=(pa+qb)/r\). Work in an eigenbasis of \(H\). Reflections changing one coordinate sign kill all expected cross terms in \(g\), so sum the per-direction formulas below with weights \(g_i^2\). For direction \(e_i\), let \(\mu\) be the mean of the other \(d-1\) eigenvalues, \(\delta=\lambda_i-\mu\), and
\[
 M_j=\mu+\delta\frac{j+2}{d+2},\qquad F(j,t)=\frac jd(t-t^2M_j/2).
\]
The fixed improvement per unit \(g_i^2\) is \(F(R,t)\). Indeed \(\|Pe_i\|^2\) has a beta law with first two moments \(p/d\) and \(p(p+2)/(d(d+2))\), and isotropy on the remaining coordinates gives the curvature term. The exact crossover criterion is
\[
 \sum_i g_i^2(-L_i+S_i+G_i)>0.
\]
Here the three contributions are
\[
\begin{aligned}
 L_i&=F(R,t)-F(r,t)
 =\frac1d\left[t-\frac{t^2}2\left(\mu+\delta\frac{2r+3}{d+2}\right)\right],\\
 S_i&=\frac rd(w-t)\left(1-\tfrac{w+t}{2}M_r\right)
   -\frac{pq}{2dr}(a-b)^2\left(\mu+\frac{2\delta}{d+2}\right),\\
 G_i&=ab(-A+aB+bC-abD/2).
\end{aligned}
\]
The lost rank costs \(L_i\). The first term of \(S_i\) is the effect of changing the mean step. The second term is always nonpositive and measures the additional cost of unequal steps at fixed mean. To verify this, the static improvement is \(F(p,a)+F(q,b)-abA\), with \(A=\delta pq/[d(d+2)]\). The pure shift contribution \(G_i\) follows by expanding the quadratic with
\[
 A=\mathbb E e_i^TQHPe_i,\quad B=\mathbb E\|QHPe_i\|^2,\quad
 C=\mathbb E e_i^T QHQHPe_i,\quad D=\mathbb E\|QHPe_i\|_H^2.
\]
For probes centered at \(\eta aPg\) and the same first output block, replace \(G_i\) by \(\eta ab(-A+aB+bC-\eta abD/2)\). If \(-A+aB+bC\le0\), any positive amount of recentering is weakly worse on that direction. A matched-rank fixed control needs \(k-1\) centered calls. Matching the full fixed rank with a centered two-batch method costs \(k+1\) calls.

## Predictions that separate the mechanisms

**Scalar curvature.** For \(H=\lambda I\), \(QHP=0\) and centered finite differences have no curvature error. In any number of orthogonal blocks the exact unclipped gap is
\[
 \frac{\lambda\|u\|^2}2\left[1-\frac1d\sum_j r_j\frac{\lambda\beta_j}4
   \left(2-\frac{\lambda\beta_j}4\right)\right].
\]
For \(\lambda=4\), even \(d\), and two batches in `recursive.plan`, the win condition becomes
\[
 .04(k-1)>1+\sum_{j=1}^2 r_j(\beta_j-1)^2.
\]
Per unit \(\|u\|^2\), the two-batch gap at 128 is 1.059095186 vs 1.055 fixed. The gain changes from \(-0.0000683514\) at 184 to \(+0.0000312457\) at 186, reaching \(+0.0025088562\) at 256. This transition is entirely explained by rank and steps. For example, \(\|u\|\le .79\) ensures that neither method clips, since every multiplier is at most 1.25. Boundary signals can activate caps, changing these numbers.

**One exceptional eigenvalue.** Put \(H=\mu I+\delta ee^T\), \(g=e\) for unit \(e\). Set \(X=\|Pe\|^2,Y=\|Qe\|^2\). Then \(QHPe=\delta XQe\). Define
\[
 x_* = \frac{p+2}{d+4},\quad y_* = \frac{q+2}{d+4},\quad
 z_* = \frac{(p+2)(q+2)}{(d+4)(d+6)}.
\]
These are the means of \(X,Y,XY\) under weighting by \(XY\). Substitution gives
\[
 G=ab\delta\frac{pq}{d(d+2)}
 \left[-1+a\delta x_*+b(\mu+\delta y_*)
 -\frac{ab\delta}{2}(\mu x_*+\delta z_*)\right].
\]

* For \(H=I+3ee^T\), \(u=e/4\), the bracket is at most
  \(-1+(5/16)(1+3(r+4)/(d+4))\le -7/32\).
  This holds even after dropping the final negative term, so shrinking the recentering factor to any \(0<\eta\le1\) still hurts. At even \(d\ge8\), both `split.feedback` and two-batch `recursive.plan` also have \(w\le .30\), making \(S\le0\) since \(M_r\le2.5\). The lost rank costs at least \(.12/d\). Consequently neither method crosses over on this signal, even as dimension grows. At 128 the ideal recursive gain is \(-0.00706770\), with \(-0.00494574\) from shifting.
* For \(H=4I-3ee^T\), \(u=e\), the recursive gain at 128 is \(+0.003044214-0.001169525-0.001967849=-0.000093160\), in order of shift, schedule and lost rank. The gain is \(-0.000008629\) at 134, \(+0.000041945\) at 136, and \(+0.001063532\) at 256. Keeping both steps at 0.30 already gives \(+0.000214174\) at 128 with 64 calls. This example separates a useful change of center from a costly change of steps.

Here the equal-batch calculations use \(p=\lceil k/2\rceil-1, q=\lfloor k/2\rfloor-1\) and the two scalar calls to `certified_block` in `extrapolate_check.py`, first with \((q/(d-p),0)\) then with \((p/d,\text{first returned guarantee})\). To check \(w\le .30\), the last multiplier is at most 1.132 since \(q/(d-p)\le1/3\). For \(q\ge3\), \(p\le q+1\) and first multiplier at most 1.25 suffice. For \(q\le2\) the first multiplier is bounded by \(1+(5/14)/(8/3-5/14)+10^{-15}\) using \(r/d\le5/14\) in the scalar recurrence. For `split.feedback`, \(m=\max(2,\lfloor(d+40)/80\rfloor)\) gives \(p=k-m-1<39m+19, q=m-1\), so \(.0005p<.2q\).

**Paired adverse events.** There is a direct distributional check for both spike examples. Couple the fixed projector to \(P+Q\) plus one independent Haar direction in the complement and let \(Z\) be its squared signal component. Then
\[
 (X,Y,Z,1-X-Y-Z)\sim\mathrm{Dirichlet}(p/2,q/2,1/2,(d-r-1)/2).
\]
Write \(J(M,N)=M-\mu N/2-\delta M^2/2\). The paired ideal gain is
\[
 J(aX+b(1-a\delta X)Y,\ a^2X+b^2(1-a\delta X)^2Y)
 -J(t(X+Y+Z),\ t^2(X+Y+Z)).
\]
This gives tails by low-dimensional integration. For the pure shift on the high spike, the gain is strictly negative whenever \(XY>0\) and \(X+Y<11/15\), using the same bracket bound before averaging. The adverse probability is at least the beta CDF \(I_{11/15}(r/2,(d-r)/2)\). Paired tails depend on the coupling. This calculation assumes nested centered spans.

## Why the noiseless spike signs survive the actual probes

For a block with orthonormal frame \(V\) of size \(s\), centered readings add a vector
\[
 \epsilon_V=-\frac h2V(I-\mathbf1\mathbf1^T/s)\operatorname{diag}(V^THV)
\]
to the projected negative gradient. On either spike \(\|\epsilon_V\|\le3h/2\). With \(h\le1/d\), \(d\ge8\), the first step norm is at most \((5/16)(1+3h/2)<.372\). Since the second projection kills the first block, its step norm is at most \((5/16)(1+3\cdot.372+3h/2)<.721\). Orthogonality makes the total norm less than .82. All clipping is inactive.

Flipping the sign of either entire frame preserves both projectors and reverses only that frame's error. Thus all cross terms with the ideal output and between the two errors vanish in expectation. The two propagated errors are \(a(I-bQH)\epsilon_1\) and \(b\epsilon_2\). The map \(I-bQH\) is nonexpansive in the \(H\)-norm because \(0\preceq H^{1/2}QH^{1/2}\preceq4I\) and \(b\le1/2\). Each frame is marginally Haar, so spherical fourth moments give
\[
 \mathbb E\|\epsilon_V\|^2=\frac{9h^2(s-1)}{2d(d+2)}
\]
on either spike. In particular each method's actual expected gap exceeds its ideal value by an amount in
\[
 \left[0,\ \frac{9(5/16)^2(k-1)}{d^3(d+2)}\right].
\]
This also bounds the absolute change in their gap difference. The bound is below \(2.04\cdot10^{-7}\) at 128 and smaller than the margins above, including \(.12/d\) for all \(d\ge8\). It applies to the code's noiseless radii \(1/d\) and \(\sqrt{2/3}/d\). Reactive errors need separate treatment since sign cancellation need not hold.

## A diagnostic that chooses which way to move the probes

The two spike signs suggest a concrete test using the discarded mean. This section uses only \(d=128,k=64\), a fixed unit vector \(e\), and the two objectives \(H=I+3ee^T,u=e/4\) or \(H=4I-3ee^T,u=e\). Thus \(Hu=e\) in both. The constant in \(f\) can be arbitrary subject to \(|f(0)|\le c/\sqrt d\), the initial report is zero, and each subsequent error has magnitude at most \(c/\sqrt d\) even if it depends on the observed queries. All bounds here hold for \(0\le c\le10^{-5}\).

1. Use 32 Haar columns at radius \(h_1=.30\) around zero. Form the projected negative gradient estimate \(G_1=V_1(\overline y_1\mathbf1-y_1)/h_1\) and first output \(x_1=\operatorname{clip}_{.80}(.30G_1)\), where clipping is Euclidean projection on the indicated ball.
2. Set \(\widehat\mu=2\overline y_1/h_1^2\) and choose \(\eta=-1\) if \(\widehat\mu<2.5\), otherwise \(+1\). Draw 32 Haar columns in the complement of the **centered** first span. Query at radius \(h_2=.10\) around \(\eta x_1\).
3. Compute \(G_2\) from the second block's centered values and its own radius. Return \(\operatorname{clip}_1(x_1+.30G_2)\). The sign changes the probe center only. This schedule uses 64 paid calls and keeps all queries feasible for arbitrary inputs.

The mean estimate obeys
\[
 |\widehat\mu-\mu|\le\frac3{32}+\frac2{h_1\sqrt{32}}+\frac{4c}{h_1^2\sqrt{128}}<1.273,
\]
because the squared projections of \(e\) on the first frame sum to at most one. Thus the sign is deterministic on each model, negative on the high spike and positive on the low spike. The centered noise vector in each block has norm at most \(c/(2h_j)\). Therefore \(\|x_1\|\le.30(1+3h_1/2+c/(2h_1))<.436\), and the second update has norm at most \(.30(1+3\cdot.436+3h_2/2+c/(2h_2))<.738\). They are orthogonal, so neither cap acts.

Let \(K=2.2\) for the high spike and \(K=1\) for the low spike. These are upper bounds on the operator norm of \(I-\eta tQH\) in the \(H\)-norm, with \(t=.30\). In the absence of subsequent error, frame sign symmetry still applies because the sign choice is fixed. The two-block finite-radius penalty is bounded by
\[
 E_h=\frac{9t^2}{d(d+2)}(K^2h_1^2p+h_2^2q).
\]
Compared with the **ideal** fixed method of rank 63 and step .30, the ideal shifted gains \(-L+G(\eta)\) are 0.0020213690 and 0.0002141741 for the high and low spikes respectively. The penalty bounds are 0.0006724169 and 0.0001509015. Thus the clean candidate's expected gap lies below the corresponding initial gap, which is at most 0.5.

For reactive errors, compare outputs at the same frames against clean readings. The displacement in \(H\)-norm is bounded by
\[
 N=t c(K/h_1+1/h_2),
\]
equal to \(5.2c\) or \(4c\). By Cauchy–Schwarz the additional expected gap is at most \(N+N^2/2\). The fixed implementation's worst-case gap is at least its ideal value, since subsequent errors may all be zero, its cap then stays inactive, and the finite-radius penalty is nonnegative. Hence the worst-case expected gap of the diagnostic beats that of `split.fixed` by at least **0.001296** on the high spike and **0.000023** on the low spike.

**A stronger fixed control overturns the conclusion about adaptation.** For both spikes \(M_{63}=2.5\), so a common constant step .40 maximizes the ideal fixed improvement. It gains \((63/128)\cdot.0125=0.00615234375\) over step .30. With 64 Haar columns, one block at radius .10, and radial clipping to one, the cap stays inactive here. Its finite-radius penalty is at most \(9(.40)^2(.10)^2\cdot63/[128\cdot130]<0.000055\). Its noise displacement in \(H\)-norm is at most \(2(.40)\sqrt{64/128}\,c/.10\), adding less than 0.000057 to expected gap. The worst case of the diagnostic is at least its ideal gap by the zero-error choice. Consequently the .40 fixed control beats this diagnostic by **more than 0.004** on both examples even under the stated noise. Moreover, with \(a=b=.40\) and equal two-block ranks, \(x_*=y_*=1/4\), so \(-1+a\delta x_*+b(\mu+\delta y_*)=0\) on both spikes. Every nonzero constant recentering factor then strictly worsens the ideal matched-step comparison. These examples expose a mechanism and the importance of the control. They do not establish an advantage over optimized one-batch designs.

## A broad no-crossover result depends on what is randomized

Take an arbitrary fixed \(H\) with spectrum in \([1,2]\). For a minimizer \(u\) uniform on the unit sphere, **both two-batch implementations lose on average to fixed at every even \(d\ge8\)**, including their noiseless finite radii. Already at matching rank and steps the ideal shift is harmful on average for every nonscalar \(H\). In contrast, if \(g=Hu\) is uniform on the unit sphere, so \(u=H^{-1}g\) is feasible, the pure ideal shift helps for every nonscalar \(H\) in the full range \([1,4]\). Both priors are independent of the frame. These averages need not describe the same worst-case objective.

To prove the sign reversal, set \(T=QHP\), \(U=QH^2P\), and use the Frobenius inner product. For spherical \(g\), conditional on the projectors, averaging \(dG/(ab)\) over directions gives
\[
 a\|T\|_F^2-\tfrac{ab}2\langle T,HT\rangle_F\ge a(1-2b)\|T\|_F^2.
\]
The terms corresponding to \(A,C\) vanish by cyclicity and \(PQ=0\).

For spherical \(u\), averaging over both sources of randomness gives instead
\[
 \frac{d\,\mathbb E G}{ab}=-A'+aB'+bC'-abD'/2,
\quad
 A'=\mathbb E\langle T,U\rangle_F,\quad B'=\mathbb E\|TH\|_F^2,
\quad C'=\mathbb E\langle T,HU\rangle_F,\quad D'=\mathbb E\langle TH,HTH\rangle_F\ge B'.
\]
Let \(\tau=d^{-1}\sum_i\lambda_i\), \(v_i=(\lambda_i-\tau)^2\), \(V=\sum_i v_i>0\), and \(\nu=\sum_i v_i\lambda_i/V\). By orthogonal invariance the quadratic form \(\mathbb E\|QKP\|_F^2\) on symmetric \(K\) is a multiple of its centered Frobenius norm squared. To see this, diagonalize \(K\) and use permutation symmetry and invariance to adding a scalar matrix. Testing \(K=ee^T\) gives coefficient \(pq/[(d-1)(d+2)]\). Thus for \(J=\mathbb E\|T\|_F^2\), polarization gives \(A'/J=\tau+\nu\). Equivalently, with weights proportional to \((\lambda_i-\lambda_j)^2\) on pairs, \(A'/J\) and \(\mathbb E\|U\|_F^2/J\) are the first two moments of \(s=\lambda_i+\lambda_j\). As \(2\le s\le4\), we have \(s^2\le6s-8\), hence \(\mathbb E s^2\le(9/8)(\mathbb E s)^2\). Subtracting \(1.5I\) from \(H\) in \(C'\) and applying Cauchy–Schwarz gives
\[
 C'\le(3/2+3/(4\sqrt2))A'.
\]

There is a simple per-coordinate formula
\[
 \frac{\mathbb E\|Te_i\|^2}{J}=\frac{1-\alpha}d+\alpha\frac{v_i}{V},\qquad
 \alpha=\frac{d(p+1)-4}{(d+4)(d-2)}\in[0,1].
\]
Indeed the numerator is a quadratic in centered eigenvalues symmetric in the other \(d-1\) coordinates, hence a linear combination of \(V,v_i\). Summing fixes one coefficient, and testing \(H=I+e_i e_i^T\) gives the ratio \(\mathbb E X^2Y/\mathbb E XY=(p+2)/(d+4)\), fixing the other. It follows that
\[
 B'/J\le2[(1-\alpha)\tau+\alpha\nu]\le2\max(\tau,\nu)\le(4/3)(\tau+\nu).
\]
Therefore
\[
 \frac{d\,\mathbb E G}{abA'}
 \le -1+\tfrac43 a(1-b/2)+b(3/2+3/(4\sqrt2))<-0.013
\]
for \(0<a,b\le5/16\), by evaluating the increasing right hand side at both upper endpoints. A scalar \(H\) makes the shift zero.

Finally the schedule term is nonpositive by \(w\le .30\) and \(M_r\le2\), and the rank term costs at least \(.12/d\) since \(\|Hu\|\ge1\). For finite radii the errors defined above satisfy \((\|\epsilon_1\|^2+\|\epsilon_2\|^2)^{1/2}\le\sqrt{k}/(2d)\le1/8\) by centering away \(I\). The first step has norm at most \((5/16)(2+1/8)<.665\). As \(\|QHP\|\le1/2\) by subtracting \(1.5I\), the full output norm is at most \((5/16)(2+1/8+.665/2)<.77\), and clipping is inactive. The fixed method's expected finite-radius penalty is bounded by \((5/16)^2 k/(4d^2)<.12/d\), while the shifted method has nonnegative penalty by the frame sign symmetry. This proves the stated average loss for the actual noiseless implementations.

## Exact general-spectrum Haar moments

For a given eigenvector, put \(m=d-1\) and \(h_j=\sum_{\ell\ne i}(\lambda_\ell-\mu)^j\) for \(j=2,3\). Rotate the eigenvector to a uniform unit vector \(v\) in the coordinates where \(P,Q\) are fixed disjoint coordinate projections. Conditional on \(v\), the rotated Hessian is
\[
 \mu I+\delta vv^T+W,
\]
where \(Wv=0\) and \(W\) is a uniformly rotated traceless matrix on \(v^\perp\) with moments \(h_2,h_3\). Set \(x=Pv,y=Qv,X=x^Tx,Y=y^Ty\). Average the following polynomials by replacing \(X^iY^j\) with \((p/2)_i(q/2)_j/(d/2)_{i+j}\), where parentheses denote rising factorials.

Write \(U=I-vv^T\), \(T=UQU\), and abbreviate
\[
 s=X-X^2,\quad z=X^2Y,\quad z_2=X^2Y(1-Y),\quad l=q-Y,\quad l_2=q-2Y+Y^2.
\]
These are \(x^TUx,x^TTx,x^TT^2x,\operatorname{tr}T,\operatorname{tr}T^2\). With \(\kappa=h_2/[(m-1)(m+2)]\) and \(c_0=1-2/m\), set
\[
 B_0=\kappa(ls+c_0 z),\qquad
 C_0=-\kappa XY[l+c_0(1-Y)],\qquad
 V_0=\kappa[s(Y-Y^2)+c_0X^2Y^2].
\]
Indeed the invariant covariance on the traceless symmetric matrices gives \(\mathbb E[WTW\mid v]=\kappa(lU+c_0 T)\), so these quantities are the conditional expectations of \(x^TWTWx,y^TWTWx,(y^TWx)^2\).

For the third moment, define
\[
 m_0=\frac{8h_3}{m(m+2)(m+4)},\quad
 m_1=\frac{2h_3}{(m-1)(m+2)(m+4)},\quad
 m_2=\frac{mh_3}{(m-1)(m-2)(m+2)(m+4)}.
\]
In an eigenbasis of \(T\) on \(v^\perp\), these are \(\mathbb E W_{ij}W_{jk}W_{ki}\) for one, two, or three distinct indices. The first follows from the sixth spherical moment, the second from \(m_0+(m-1)m_1=\mathbb E[W_{ii}(W^2)_{ii}]=2h_3/[m(m+2)]\), and the third from \(m_0+3(m-1)m_1+(m-1)(m-2)m_2=h_3/m\). Sign symmetry kills the off-diagonal entries of \(\mathbb E[WTWTW\mid v]\). Grouping diagonal terms by index coincidences gives
\[
 J_3=\mathbb E[x^TWTWTWx\mid v]
 = [m_2 l^2+(m_1-m_2)l_2]s+2(m_1-m_2)lz+(m_0-3m_1+2m_2)z_2.
\]
Finally \(QHx=\delta Xy+QWx\), so the conditional polynomials to average for \(A,B,C,D\) are
\[
\begin{aligned}
 A_v&=\delta XY,\\
 B_v&=\delta^2X^2Y+B_0,\\
 C_v&=\mu A_v+\delta^2XY^2+C_0,\\
 D_v&=\mu B_v+\delta(\delta^2X^2Y^2+V_0)+2\delta X C_0+J_3.
\end{aligned}
\]
They reduce to the spike formula when \(h_2=h_3=0\). No dimension-dependent integration remains. A minimax bound over smooth functions would require additional arguments. Caps, noise and varying Hessians can change the comparison, and an input used to certify a worst-case guarantee need not describe a typical signal.
