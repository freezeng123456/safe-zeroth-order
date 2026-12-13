# Exact leading small-noise constant against adaptive probes

Use the notation and online sphere coordinates from bayes.md. For the subclass with known exact initial zero, write D for Bayes MSE in the observed coordinates Z (before division by d). The following construction gives the minimax lower bound
\[
 R\ge 1-\rho+\rho a^2(1-o(1)),\quad a\downarrow0,
\]
uniformly over dimensions. This matches unshrunk orthogonal probes with known clean offset. If the initial reading itself has error, the lower bound still applies.

Fix \(0<\delta<1/2\), \(b=(1-\delta)a\), \(r=\delta a\). Choose independent symmetric \(S_i\in[-1,1]\) with positive density bounded below, variance v arbitrarily near 1 (e.g., a small uniform component and concentrated near both endpoints). Their Stein kernel \(\tau(s)=\int_s^1 t p_S(t)dt/p_S(s)\) is bounded by a fixed constant A. Add independent errors \(bS_i+J_i\) with \(J_i=rT_i\), where T has density proportional to \((1-t^2)^3\) on \([-1,1]\). Set \(W=-(\log p_T)''(T)\ge0\), which has finite mean. The adversary need not adapt.

## Fisher bound

Condition on a fixed private seed. The likelihood conditional on Z,S factors as \(\prod_i p_J(y_i-B_i(y)z-bs_i)\). All differentiation below holds y fixed, so no query regularity is needed. With conditional expectations given Y,S, define
\[
 F=\mathrm{diag}(\mathbb E[W_i\mid Y,S])/r^2,\quad
 H=\mathbb E[-\nabla^2\log p_k(Z)\mid Y,S],\quad J=H+B^\top F B.
\]
For \(d-k>4\), the prior and first derivatives vanish at its boundary. The jitter density has the same property. J is the second moment of the posterior Z-score g. Let \(q_i=(\log p_J)'(y_i-B_iz-bs_i)\). Posterior integration by parts gives
\[
 \operatorname{Cov}(Z\mid Y,S)\succeq J^{-1},\qquad
 \operatorname{Cov}(q\mid Y,S)\succeq FBJ^{-1}B^\top F,
\]
since \(\mathbb E[Zg^\top\mid Y,S]=-I\) and \(\mathbb E[qg^\top\mid Y,S]=-FB\). Unconditionally \(\mathbb E\|q\|^2=\mathbb E\operatorname{tr} F\) by ordinary integration by parts. Thus
\[
 \mathbb E\|\nabla_s\log p(Y\mid S)\|^2
 = b^2\mathbb E\|\mathbb E[q\mid Y,S]\|^2
 \le b^2\mathbb E\operatorname{tr}(F-FBJ^{-1}B^\top F).
\]

Set \(C=\mathbb E[(d-k-2)(d+\|Z\|^2)/(d-\|Z\|^2)^2\mid Y,S]\), so \(0\prec H\preceq CI\) and \(\mathbb EC\le 2(d-2)(d-4)/[d(d-k-4)]\le10\) if \(d\ge9\). The beta moment yields the first inequality. For \(K=L/r^2\), let \(P=I-F^{1/2}BJ^{-1}B^\top F^{1/2}\). Then \(0\preceq P\preceq I\), and \(\operatorname{tr} P=\operatorname{tr}(HJ^{-1})\le\min(k,C\operatorname{tr} J^{-1})\), since B is square. Therefore
\[
 \mathbb E\operatorname{tr}(FP)\le K(MD+10k/M)+k\mathbb E[(W-L)_+]/r^2
\]
for every \(M>0\), by splitting at \(C=M\) and using \(\mathbb E\operatorname{tr} J^{-1}\le D\). The bounded Stein kernel and integration by parts in S give
\[
 m:=k^{-1}\mathbb E\|\mathbb E[S\mid Y]\|^2
 \le A^2(b/r)^2[L(MD/k+10/M)+\mathbb E(W-L)_+].
\]
Indeed \(\mathbb E[S_i\mid Y]=\mathbb E[\tau(S_i)\partial_{s_i}\log p(Y\mid S)\mid Y]\). For fixed jitter fraction and sign law, if \(D/k\le 2a^2\), then m tends uniformly to zero by taking a to zero, M to infinity, then L to infinity. Larger D already suffices.

## From hidden signs to loss

For \(\widehat Z=\mathbb E[Z\mid Y]\), predictability gives \(\mathbb E\|B^\top S\|^2= v\sum_i\mathbb E\|B_i\|^2\le kv\), since every cross term vanishes. Therefore
\[
 \sqrt{kv D}\ \ge\ \mathbb E[S^\top B(\widehat Z-Z)]
 = kbv-\mathbb E[\mathbb E[S\mid Y]^\top\mathbb E[bS+J_{\rm noise}\mid Y]]
 \ge k(bv-a\sqrt m).
\]
Taking v to 1 and \(\delta\) to zero after the small-a limit proves the claim.

For the finitely many dimensions below 9, one can replace the marginal sphere density *only in the calculation of the observed-coordinate Bayes risk* by its normalized restriction with a smooth taper \(p_k(z)(1-\|z\|^2/R_0^2)_+^3\) or a taper tending to 1. A precise choice tending to 1 is \(p_k(z)[q/(q+\epsilon)]^3\) on its support with \(q=1-\|z\|^2/d\). Its mass tends to 1. Its log Hessian need not have a sign, so take C as the conditional mean of the operator norm of the new potential Hessian (finite). The score second moment J is positive definite by \(\mathbb E[Zg^\top\mid Y,S]=-I\). To avoid assuming \(H\succeq0\) in the estimate for P, instead replace J in both covariance lower bounds by \(CI+B^\top FB\succeq J\), taking C at least 1. The same proof then uses \(\mathbb E C\) in place of 10. Multiply the lower bound for observed-coordinate risk by the taper mass and let \(\epsilon\downarrow0\). The original untouched-coordinate bound is unchanged.
