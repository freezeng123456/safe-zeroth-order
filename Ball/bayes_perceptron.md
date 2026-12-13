# A sharp large-noise exponent with adaptive private probes

Take d at least two and scale the clean shifted quadratics as in bayes.md. Let \(Z=\sqrt d\,u\) uniform on the sphere of radius \(\sqrt d\), and allow the adversary to perturb each probe \(X=\langle x,Z\rangle\), \(\|x\|\le1\), by at most \(a=c/4\). The initial reading on this subclass is exact. Let R be minimax squared error in u, so the objective gap is 2R. The result below covers the high-noise regime \(\log d\ll a^2\), including the threshold for zero improvement up to lower-order terms. It does not cover the iterated limit with d growing first at fixed a.

## Bound

Set \(p=1/(4d)\), \(T(t)=(1-t^2/d)_+^{(d-1)/2}\), and choose \(0<\delta<a\), \(L=2a-\delta\). For \(t\ge\delta\) put
\[
 B_t=4k\,p^{-1-t^2/\delta^2} T(t).
\]
If \(\delta^2\ge 4\log(1/p)\) and \(B_\delta\le p/(8dk)\), then
\[
 \boxed{R\ge 1-kB_L-2(kB_L)^2.}
\]
Here \(k=\lfloor d/2\rfloor\). The estimate is meaningful only when its right-hand side is positive. For \(L\ge\sqrt d\) take \(B_L=0\).

## Reference sign law

Freeze the algorithm's private tape for the proof. Consider histories consisting of replies \(\pm(a-\delta)\), identified by signs. A state vector w starts at zero, predicts sign \(s=\mathrm{sign}\langle w,x\rangle\) with a fixed convention for ties, and updates to \(w+yx\) only if the emitted sign \(y\ne s\). For the reference law Q, independently reset w to zero with probability p before each prediction and flip the prediction with probability p. This defines a distribution on histories with each conditional sign probability at least p. It is implemented conceptually by marginalizing the hidden state from the observed past.

For any prefix g of a history h, start a new state just after g. Count its mistakes m on the suffix of h with no more resets. Then
\[
 Q(h)\ge Q(g) p^{m+1}(1-p)^{2k}\ge Q(g)p^{m+1}/2 .
\]
This uses only the event of a reset at the first suffix step followed by no more resets, and prescribed flip bits. For the empty suffix the displayed inequality is immediate.

## Actual adversary

An active point has satisfied \(|X|\le\delta\) at every past probe. At the current query, a still-active point with \(|X|\le\delta\) can send either sign. It uses probabilities close to Q, specified below. At the first exit \(|X|>\delta\), start a fresh deterministic state w at zero and use this state forever. Predict and emit the predicted sign whenever feasible, and flip it only when required. A mistake thus implies \(yX>\delta\). At any time when \(|X|>L\), expose the exact projection and send exact replies thereafter. These exposed paths are analyzed separately. All emitted values are feasible. The state prediction and update use only the observed history from the first exit, with no future private bits.

For m mistakes since exit the state is a signed sum of the mistaken queries. On each mistake the cross term with the previous w is nonpositive, so \(\|w\|^2\le m\). Yet \(\langle w,Z\rangle>m\delta\). For a fixed transcript and exit time the state is fixed. The prior probability of these inequalities is at most \(T(\delta\sqrt m)\), since every unit projection obeys \(\Pr(|X|>t)\le T(t)\). The latter follows by normalizing a standard Gaussian and using \(2\Phi(-s)\le e^{-s^2/2}\) before averaging over the remaining squared norm. For zero mistakes use the first exit condition instead.

## Controlling likelihoods on every history

Write \(\ell_h(z)=\Pr(h\mid Z=z)/Q(h)\) for a binary history h. Assume inductively that it lies in \([3/4,2]\) on the active set. At the next query and for any \(t\ge\delta\), the normalized mass \(\int\ell_h(z)\,d\pi(z)\) of all paths that have exited by this query and satisfy \(|X|>t\) now is at most \(B_t\). At t equal to \(\delta\) the same bound covers **all** paths outside the updated active set, even if the current projection is small.

Indeed, split by the first exit time s up to and including the current query. If the exit occurred earlier, let g be the history ending just before s. After g the path is deterministic. Thus \(\ell_h\le 2Q(g)/Q(h)\le4p^{-m-1}\) on that part, with m mistakes through h. The prior measure is at most \(T(\max(t,\delta\sqrt m))\), using the first exit for the all-exits version at \(t=\delta\). For a new exit use the active bound and m zero. The function \(p^{-v} T(\delta\sqrt v)\) decreases for nonnegative v because \((d-1)\delta^2/(2d)\ge\log(1/p)\). Each part therefore contributes at most \(4p^{-1-t^2/\delta^2}T(t)\), and there are at most k parts.

## Balancing the vector mean

Let C be the updated active set. With \(\pi\) the spherical prior, define
\[
 M=\int_C zz^\top\ell_h\,d\pi,\quad
 m_h=\int z\ell_h\,d\pi.
\]
Since \(\pi(C^c)\le kT(\delta)\) for this fixed history, \(M\succeq(3/4)(1-dkT(\delta))I\succeq I/2\). On \(C^c\), denote the normalized first moments of points deterministically sending plus, minus or an exposed response by \(A_+,A_-,A_E\), respectively. The sum of their norms is at most \(\sqrt d B_\delta\), and \(\|A_E\|\le\sqrt d B_L\).

For \(r=Q(+\mid h)\), use on C the plus probability
\[
 r+\langle v,z\rangle,\qquad v=M^{-1}\big[r A_--(1-r)A_+\big].
\]
This is a valid probability since \(|\langle v,z\rangle|\le 2dB_\delta\le p/(4k)\). Both sign likelihoods relative to Q lie in \([1-1/(4k),1+1/(4k)]\). Over at most k active steps the ratio stays in \([3/4,2]\), closing the induction from the empty history. A direct substitution gives
\[
 m_{h+}=m_{h-}=m_h-A_E.
\]
All integrals in this construction can be evaluated from the prior, queries and observed past by replay. The adversary's hidden exit time on a given true input can likewise be reconstructed. Freezing its independent random tape by averaging is valid against a private algorithm because this rule does not depend on the algorithm's private seed.

## Risk and asymptotics

The exposure probability is at most \(kB_L\) by summing Q-weighted bounds over all binary histories. Each surviving binary path satisfies \(\|m_h\|\le k\sqrt d B_L\) and \(\int\ell_h\,d\pi\ge1/2\). Its contribution, summed over paths, to \(\mathbb E\|\mathbb E[u\mid\text{data, seed}]\|^2\) is at most \(2(kB_L)^2\). The exposed paths contribute at most their probability. This proves the claimed bound.

For \(\log d=o(a^2)\) choose \(\delta^2=a\sqrt{\log(4d)}\), so \(\log d\ll\delta^2\ll a^2\). If \(\limsup a/\sqrt d<1/2\), then
\[
 \log(1-R)\le(1+o(1))\frac{d}{2}\log(1-4a^2/d).
\]
An orthogonal soft threshold under known exact offset gives the reverse log estimate via \(\rho\mathbb E[(Z_1^2-4a^2)_+]\). The same exponent holds with an unknown offset using paired opposite probes, at the cost of a constant factor in the gain. In particular the exponent is \(-2a^2(1+o(1))\) when \(a^2=o(d)\). Also \(\delta=\sqrt{40\log(4d)}\) satisfies the two conditions for all sufficiently large d, so \(R=1\) exactly once \(2a\ge\sqrt d+\sqrt{40\log(4d)}\).

## Verification notes and scope

* The two response intervals in X are \([-\delta,L]\) and \([-L,\delta]\). They overlap on exactly the required core. A wrong prediction in the deterministic phase is corrected only when it is infeasible. This distinction is essential for the signed-sum inequality. For m zero the inequality \(\langle w,Z\rangle>m\delta\) is not invoked.
* For a private algorithm, hold the tape fixed in every history probability and prior integral. Every probe along a fixed binary history is then fixed, even when it would be surprising for a given z. The adversary evaluates quantities only along the realized history using the visible probe sequence. Neither alternative future probes nor an integral over the private seed is used. Early stopping can be padded with zero probes. A deterministic choice of the error tape and input attains at least the Bayes lower bound in the supremum sense.
* To check the normalization, \(Q(h)\) is a reference mass and \(m_h\) is **not** a conditional mean. In particular \(r m_{h+}=r\int_C z\ell_h\,d\pi+Mv+A_+\), which is \(r(m_h-A_E)\) exactly. The analogous minus identity subtracts \(Mv\). At a leaf the contribution to the explained squared norm is \(Q(h)\|m_h\|^2/[d\int\ell_h\,d\pi]\). Thus neither the number of leaves nor the smallest leaf mass enters the bound.
* For the matching upper bound, use \(j=\lfloor k/2\rfloor\) paired antipodal orthogonal directions and estimate each scaled coordinate with \(S(y)=\operatorname{sign}(y)(|y|-a)_+\). A difference of opposite readings divided by the appropriate factor has noise at most a even when the two errors are chosen causally. Pointwise \(|S(y)-X|\le\min(|X|,2a)\) and \(|S(y)|\le |X|\), so the output is in the unit ball. At radius r the MSE upper bound \(r^2-(j/d)\mathbb E[(r^2 Z_1^2-4a^2)_+]\) is increasing in \(r^2\) since \(\mathbb E Z_1^2=1\). For \(4a^2+2<d\), integrate the beta density of \(Z_1^2/d\) over \([(4a^2+1)/d,(4a^2+2)/d]\) to get
\[
 \mathbb E[(Z_1^2-4a^2)_+]\ge \frac1{2d}\left(1-\frac{4a^2+2}{d}\right)^{(d-3)/2},\qquad d\ge3.
\]
This verifies the reverse logarithmic estimate without exchanging tail and dimension limits.
* The proof matches logarithmic gain only. It leaves the gain's multiplicative constant, dimensions with \(a^2=O(\log d)\), and the precise transition when \(2a\) is within order \(\sqrt{\log d}\) of \(\sqrt d\) open. The lower bound applies to any class containing the shifted quadratics. The matching construction here is only for those quadratics. The adversary is information-theoretic and does not supply an efficient numerical implementation.
