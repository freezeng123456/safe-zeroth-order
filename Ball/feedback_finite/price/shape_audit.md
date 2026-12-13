# Audit of the two upper bounds for the shaped family

Both constants hold for this family with exact values and arbitrary positive query radii up to one. The adaptive design needs two batches. The fixed design uses two radii on one axis. Both use exactly $k=d/2$ paid calls for even $d\ge4$, plus the given value $f(0)=0$. The errors below are uniform over the family, and the direction $u$ is fixed before the private Haar frame is drawn.

## Admissibility and the middle interval

Write $L=5/2$, $|\lambda-L|,|\beta-L|\le .005$, $\|u\|=1$, $s=u^\top x$. Let $T(z)$ equal $3z^2-2z^3$ on $[0,1]$ with constant extensions zero on the left and one on the right. Put
$$
 \psi(s)=s^2 T((s-.2)/.15),\quad \chi(s)=T((s-.65)/.35),\quad
 Q=(\lambda-L)^4+(\beta-L)^4,\quad D=\frac{\lambda\beta}{2(\lambda+\beta)}-L/4+Q.
$$
For
$$
 f(x)=\frac{\beta}{2}\|x\|^2-\lambda s+
       \frac{\lambda-\beta}{2}\psi(s)+D\chi(s)
$$
the two clipped functions have continuous first derivatives. Almost everywhere,
$$
 |\psi''|\le 2+4(.35)(1.5)/.15+6(.35/.15)^2<49,
 \qquad |\chi''|\le 6/.35^2<49.
$$
The rational term in $D$ increases in both parameters, giving $|D|\le .005/4+2(.005)^4$. The longitudinal curvature differs from $\beta$ by less than $.307$, and all transverse curvatures equal $\beta$. Integration across the finitely many joins gives global 1-strong convexity and 4-smoothness. Since $\psi'(1)=2$ and $\chi'(1)=0$, $\nabla f(u)=0$ and $f(u)=-\lambda/2+D$.

Let $m=k-1$, let $P$ project onto the first $m$ Haar axes, and put
$$
 p=\|Pu\|^2,\qquad z=\lambda Pu,\qquad K=\beta+(\lambda-\beta)p.
$$
On $E=\{|p-1/2|\le .05\}$ the vector $x_*=z/K$ has norm below $.75$ and $s=\lambda p/K\in(.44,.56)$. Here $\psi(s)=s^2$, $\chi(s)=0$ and $P\nabla f(x_*)=0$, so $x_*$ is the unique span optimum. Its absolute gap is
$$
 G(p)=\lambda/2-D-\frac{\lambda^2p}{2K}.
$$
Use this formula as a bounded smooth continuation outside $E$. Since $p\sim\operatorname{Beta}(m/2,(d-m)/2)$, $\Pr(E^c)=O(e^{-c_0d})$ for some $c_0>0$, by the independent chi-square representation. All unit-ball answers have gap at most 8 by smoothness. Therefore replacing a bounded expression on $E^c$ costs exponentially little.

## Two batches

Query $\eta e_i$ on the first $m$ axes with $\eta=\min(.1,d^{-2})$. In that region the forward estimates give exactly
$$
 \tilde z=\sum_{i=1}^m[-f(\eta e_i)/\eta]e_i
         = z-\frac{\beta\eta}{2}\sum_{i=1}^m e_i,
 \qquad \|\tilde z-z\|=O(d^{-3/2}).
$$
Take $e=\tilde z/\|\tilde z\|$, $t=1/\sqrt 2$, query $te$, and form
$$
 \tilde K=2[f(te)+t\|\tilde z\|]/t^2.
$$
Return $\tilde z/\tilde K$ projected onto the unit ball. If $\tilde z=0$, use $e=e_1$ and return zero. If $\tilde K\notin[2,3]$, return zero.

On $E$, $e=z/\|z\|+O(d^{-3/2})$ and $s(te)=\sqrt{p/2}+O(d^{-3/2})$ lies strictly between $.35$ and $.65$ for sufficiently large $d$. Thus
$$
 \tilde K=\beta+(\lambda-\beta)(u^\top e)^2+
          2(\|\tilde z\|-z^\top e)/t=K+O(d^{-3/2}).
$$
The reading recovers the exact curvature for ideal directional data. Positive radii incur the displayed error. The answer differs from $x_*$ by $O(d^{-3/2})$ within the span, so the gap above $G(p)$ is $O(d^{-3})$ by span stationarity and smoothness.

## Fixed batch

Use radius $a=.05$ on each of the $m$ axes and radius $2a$ on the first. The initial quadratic formula holds for all $u$ at these sites. In particular,
$$
 \beta=\frac{f(2ae_1)-2f(ae_1)}{a^2},\qquad
 z_i=\beta a/2-f(ae_i)/a.
$$
Set $\widehat\lambda=\sqrt{2}\|z\|$ and $\widehat K=(\beta+\widehat\lambda)/2$. Return $z/\widehat K$ projected onto the unit ball. On $E$ the answer is interior with $s\in(.4,.6)$. The scalar quadratic on that segment gives the exact excess
$$
 H(p)=\frac{\lambda^2p}{2K\widehat K^2}(\widehat K-K)^2,\qquad
 \widehat K-K=(\beta-\lambda/2)(p-1/2)+O((p-1/2)^2).
$$
Thus a norm estimate of $\lambda$ incurs a second-order loss even though the $m$ projected linear coefficients are recovered exactly.

## Uniform maximization

For $v=p-1/2$, the beta moments imply $\mathbb E v=-1/d$, $\mathbb E v^2=1/(2d)+O(d^{-2})$ and $\mathbb E|v|^3=O(d^{-3/2})$. The last estimate also follows from the chi-square tail bound around $m/d$. Taylor expansion on $E$ uses
$$
 G(1/2)=L/4-Q,\quad G'(1/2)=-\frac{2\lambda^2\beta}{(\lambda+\beta)^2},
 \quad G''(1/2)=\frac{8\lambda^2\beta(\lambda-\beta)}{(\lambda+\beta)^3}.
$$
For either design the expected absolute gap is $L/4-Q+C/d+O(d^{-3/2})$, where
$$
 C_{\rm adaptive}=\frac{4\lambda^3\beta}{(\lambda+\beta)^3},\qquad
 C_{\rm fixed}=C_{\rm adaptive}+\frac{\lambda^2(2\beta-\lambda)^2}{4(\lambda+\beta)^3}.
$$
Both coefficients are Lipschitz on the parameter square. With $\rho=\max(|\lambda-L|,|\beta-L|)$, the improvement over evaluating at $(L,L)$ is bounded above by $\sup_{\rho\ge0}(O(1)\rho/d-\rho^4)+O(d^{-3/2})=O(d^{-4/3})$. Evaluating at $(L,L)$ also gives a lower bound for each specific design's supremum. Consequently their respective worst expected gaps are
$$
 L/4+L/(2d)+O(d^{-4/3}),\qquad L/4+17L/(32d)+O(d^{-4/3}).
$$
These calculations certify upper bounds on the two minimax risks within the shaped family. Establishing a separation requires a lower bound for arbitrary fixed designs. The asymptotics alone give no crossover dimension for this narrow parameter square.
