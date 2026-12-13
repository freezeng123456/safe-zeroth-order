# Independent audit of positive-noise progress without a gap estimate

[Theorem](unknown.md) · [Solver](solver.py) · [Game](README.md)

I found no defect for $\delta>0$ in the mathematical policy. Here exact real arithmetic means the floating suppression parameter `unit` is zero. The rates refer to the two-batch and adaptive columns, with a fixed clean objective and safety on every admissible run. The proof of vanishing normalized pilot error at small $t$ uses $d\to\infty$. Keeping one lost coordinate explicit also covers fixed dimensions.

**Extension.** The unchanged policy has a constant lower bound on expected fractional progress for every bounded range of $t$, including $t\asymp1$. In fact for any fixed $0<\kappa<1/10{,}485{,}760$, uniformly over $0<t\le\kappa\log d$ and all sufficiently large $d$, its guarantee is at least
$$
 \frac{1}{12000}\exp(-5{,}242{,}880\,t).
$$
These deliberately loose constants establish the order only. They provide no moderate-dimensional crossover estimate.

## Policy and certificates

The code evaluates the pilot before the independent pair. Both sets of sites are independent of all reports, so this is a valid first batch. The cost is $m+2+1=k$, $m=k-3$. With zero pilot norm the last site is a paid dummy and the trial certificate is zero. For $r>0$ the stationary multipliers of the two secant quadratics are $1/2+C/r^2$ and $1/2+C/(4r^2)$, as implemented. The first bound follows from strong convexity and the second from convexity of $2\|x\|^2-f(x)$. In particular the chosen certificate dominates $C\ge f(0)-f(x)-4\delta$ at the trial, and always dominates zero.

The pair's two signed lower bounds sum to $[-4\delta-1.5(a^2+b^2)]/(a+b)<0$. At most one is positive. Its magnitude is bounded by the true directional gradient and hence by 4. The signed step and $m_{\rm pair}^2/8$ certificate are valid even if a radius is capped. The branches have probabilities $1/2,1/4,1/4$. The high-noise radius is $2\sqrt{2\delta/3}$, exactly the [antipodal radius](upper_audit.md#two-calls-attain-the-exponent). Thus the lower guarantee from that proof loses at most a factor two, negligible after taking logarithms and dividing by $d\epsilon$. The [two detection spacings](thresholds.md#two-readings) are uncapped for $\delta\le1/8$. On an open set of directions one has strictly positive gain whenever $\Delta>2\delta$. All comparisons are pointwise in the errors.

**Implementation caveat.** Even for positive noise, the strict-progress result requires ignoring the machine-precision suppression in the NumPy wrapper. To see why, take the [indistinguishable pair](../simplex/stall_audit.md#indistinguishability-at-equality) with respective gaps $2\delta$ and zero. Subtract $\tau x_1$ from both objectives and the common replies, along the first objective's minimizer direction. All error bounds remain valid. For sufficiently small $\tau>0$ both minimizers remain in the ball and the first gap strictly exceeds $2\delta$. The second gap is at most $\tau^2/2$ by strong convexity. Both certificates on the common replies are therefore at most $\tau^2/2$ on every run. For any fixed positive suppression coefficient $u$, choose $\tau^2/2<u\delta$. With that coefficient both certificates are discarded on every tape even in otherwise exact arithmetic. This observation concerns the final numerical filter. The zero-noise branch and floating-point roundoff are outside the audit.

## Small $t$ with the lost direction retained

Use $B_0=\sqrt{2D}$, $p=-\nabla f(0)/B_0$, $q=V^\top p$, $w=W/B_0$, and $J=I-\mathbf1\mathbf1^\top/m$. We have $1\le\Delta/D\le\|p\|^2\le4\Delta/D\le8$. Completing the smoothness square about $-\nabla f(0)/4$ and projecting the raw candidate onto the ball gives
$$
 \frac{f(0)-f(x)}D\ge\frac14(\|q\|^2-\|w-q\|^2).
$$
The comparison point belongs to the ball by the minimizer bound. Haar invariance gives $\mathbb E\|q\|^2=m\|p\|^2/d$ and $\mathbb E\|(I-J)q\|^2=\|p\|^2/d$.

Condition on level zero and take $t\le10^{-4}$. Then $h^2=c/2=D\sqrt t/2$. The centered clean remainder divided by $hB_0$ has mean squared norm at most $m(1.5h/B_0)^2/(d-1)$ by spherical Poincaré and the least-squares property of the sample mean. Subtracting $1.25\|x\|^2$ from $f$ leaves gradient Lipschitz constant $1.5$ by the Hessian bounds almost everywhere, which yields the stated remainder constant. Centered reporting errors cost at most $\sqrt m\,\delta/(hB_0)$ in norm. Firm thresholding moves each coordinate by at most $3\delta/(hB_0)$. Thus
$$
 (\mathbb E\|w-Jq\|^2)^{1/2}
 \le(.75+4/\sqrt2)t^{1/4}\le3.6t^{1/4}.
$$
No independence of errors or pilot directions is needed. Apply the triangle inequality in mean square once more to get an upper bound $\|p\|/\sqrt d+3.6t^{1/4}$ on the root mean squared error from $q$. Set $\alpha=(m-1)/(4d)$ and $\beta=1.8t^{1/4}/\sqrt d$. Whenever $\alpha\ge\beta$, use $\alpha\|p\|^2-\beta\|p\|\ge(\alpha-\beta)\Delta/D$, the trial check, and safety at other levels. This yields
$$
 \mathbb E[(f(0)-f(X))/\Delta]
 \ge .8\left[\alpha-\beta-3.24\sqrt t-4\sqrt{t/d}\right].
$$
For $d\ge12$ and $t\le10^{-6}$ this exceeds $.01$ since $\alpha\ge1/26$. For $d\ge1024$ and $t\le10^{-4}$ it exceeds $.06$. The limiting lower bound as $d\to\infty$ and $t\to0$ is $.1$.

## Level mass and tails, including bounded $t$

Take $10^{-4}\le t\le\kappa\log d$. The initial ratio satisfies $R_0^2=\max(8D,4/\sqrt t)$, so $R_0\le20$. The first level reaching $R=B_0/h\ge512$ has $R<512\sqrt2$ and
$$
 j\le17+\tfrac12\log_2 t,\qquad
 \Pr(j)=.2R_0^2/R^2\ge .4/(512^2\sqrt t).
$$
The implementation cap is therefore inactive at the relevant level for large $d$. Put $A=R\epsilon$, $S=dA^2=R^2t$ and $L=1.5/R$. Uniformly, $A\to0$ and $S\ge26$. Centered report errors are bounded by $2\delta/(hB_0)=A$ coordinatewise and the threshold is $3\delta/(hB_0)=1.5A$.

For the normalized remainder $l$ and median $M$ in [the proof](unknown.md#rare-coordinates-at-intermediate-noise), spherical isoperimetry gives $\Pr(|l-M|>s)\le2e^{-ds^2/(4L^2)}$ for $d\ge4$. Integrating yields
$$
 \mathbb E\exp\{d(l-M)^2/(16L^2)\}\le1+2\int_0^\infty e^{-3u}\,du=5/3.
$$
Jensen gives the same estimate for $\bar l-M$. The mean $\bar q$ is a spherical linear functional of Lipschitz constant $\|p\|/\sqrt m\le L$ for all sufficiently large $d$ uniformly over the selected levels. Its median is zero. Thus for $U_i=|\bar q|+|l(v_i)-M|+|\bar l-M|$ a union bound gives
$$
 \Pr(U_i>x)\le5\exp[-dx^2/(144L^2)].
$$
At $x=A/4$ the exponent coefficient $1/(2304L^2)$ exceeds 50. To include both the negative contribution and the cost of missed good coordinates, integrate the last bound to obtain
$$
 \mathbb E\left[(A^2+(A+U_i)^2/2)\mathbf1_{U_i>A/4}\right]
 \le5[(2+1/16)A^2+144L^2/d]e^{-49S}
 \le11 A^2 e^{-49S}.
$$

On $U_i\le A/4$ we have $|z_i-q_i|\le1.25A$. Whenever retained, $w_i$ has the correct sign and magnitude at most $2(|q_i|-.25A)_+$. For $|q_i|\ge4A$ its magnitude relative to $|q_i|$ lies in $[.625,1.3125]$, implying $q_iw_i-w_i^2/2\ge A^2$. Off the good event concavity bounds the same summand below by $-(A+U_i)^2/2$.

For $q_i/\|p\|$ the sphere density normalizer exceeds $\sqrt d/3$ eventually. Throughout $[4A,4.01A]$ the power $(1-x^2)^{(d-3)/2}$ exceeds $e^{-9S}$ since $A\to0$. Consequently
$$
 \Pr(|q_i|\ge4A)\ge\frac{\sqrt S}{300}e^{-9S}\ge e^{-10S}
$$
already for $S\ge26$. Subtracting the preceding penalty leaves expected summand at least $A^2e^{-10S}/2$.

Since $m\ge d/3$ eventually, conditional expected decrease in units of $D$ is at least $S e^{-10S}/12-4\epsilon$. The second term is at most $S e^{-10S}/24$ eventually, uniformly, because $10S\le5{,}242{,}880\,\kappa\log d$ with coefficient strictly below $1/2$. Divide by $\Delta/D\le2$ and multiply by the level mass to obtain at least $\sqrt t\,e^{-5{,}242{,}880t}/120$. This proves the extension by the small-$t$ estimate above. The constants are sensitive to the proof's chosen level and have no role in the algorithm.
