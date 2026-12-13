# Exact minimax risk with a parallel second batch

Take $k=\lfloor d/2\rfloor$, exact function values, one free reading $f(0)=0$, and sites and output in the unit ball. Nature fixes a unit vector $e$ and $q\in[0,1]$ before the learner's private randomness. On the family below, for **every $d\ge30{,}000$**, two batches attain the unrestricted rank-$k$ lower bound $M_d$ exactly. At any fixed $(e,q)$ their expected gap is at most $M_d-.0007q$. The threshold is sufficient. This result does not address positive errors or the whole smooth strongly convex class.

Frame-coordinate decoder and checks (archived path `parallel_upper.py`)

## Profile and benchmark

Write $A=.05$, $E=.45$, $B=.541$, $C=3.123$ and
$$
 \psi_A(t)=1.5t-.625[(t-A)_+^2-(t-E)_+^2],\qquad
 \psi_B(t)=1.5t-1.5(t-B)_+^2 .
$$
On $[-1,1]$ put $D=\psi_A^{-1}\circ\psi_B-\mathrm{id}$,
$\psi_q(t)=\psi_A(t+qD(t))$ and $f(x)=\|x\|^2/2-\psi_q(e^\top x)$.
The interpolation here occurs **inside** the A signal, unlike the [earlier family](continuum.md). On $[E,1]$ the two interpretations agree since $\psi_A(t)=t+.125$ there and $D\ge0$. Use the tangent extension above 1, and $1.5t$ below $-1$.

For clarity, the required curvature holds. Up to $A$ both signals are linear. For $A<t<\psi_A(E)/1.5$, put $z=t+D(t)$ and $r=z'-1=1.5/\psi_A'(z)-1\in[0,.5]$. Substitution gives
$$
 \frac{\psi_A'(t+qD(t))}{\psi_A'(z)}
 =1+\frac{(1-q)r^2}{2(1+r)},\qquad
 \psi_q''(t)=-1.25(1-q)\left[1-\frac{q r^2(3+r)}2\right].
$$
Up to $E$ from that crossing, $z'=1.5$, so $\psi_q''$ is either zero or $-1.25(1+.5q)^2$. Beyond $E$ the mixture has curvature in $[-3,0]$. The first derivatives join continuously, giving 1-strong convexity and 4-smoothness. The minimizer is $e[1+(C-1)q]/(1+3q)$. Writing $L_q$ for the clean gap, at actions with $e^\top X\ge E$ completing the square gives
$$
 L_q(X)=(1-q)L_0(X)+qL_1(X)-J(q),\qquad
 J(q)=.096141125\,q(1-q)/(1+3q).
$$
The improvements over zero at the two endpoints are $.625$ and $.780119625$.

For $y$ let $y_0$ be its projection to the ball and put
$$
 T_A(y)=y_0\min\left(1.5,\max\left(1,\frac{1.5+1.25 A}{1+1.25\|y_0\|^2}\right)\right).
$$
For a true projection $\ell$ of $e$, this solves $X=\ell\psi_A'(\ell^\top X)$ in the observed span. Its length is at most one and $T_A$ is 1.5-Lipschitz by the radial and transverse derivatives. At $q=0$ grant a fresh Gram–Schmidt coordinate of a uniformly random $e$ per paid call, padding dependent queries. Each reply can be simulated. Conditional on the tape and revealed coordinates the residual direction is still uniform. Thus even with sequential feedback $P=\|\ell\|^2$ has law $\operatorname{Beta}(k/2,(d-k)/2)$. Conditional Jensen and dropping any unobserved component of the action give the lower bound
$$
 M_d=\mathbb E\, M(P),\qquad M(P)=L_0(T_A(\ell)).
$$
Here $e^\top T_A(\ell)=\ell^\top T_A(\ell)$, and $M(P)=(1-P)/2$ when $P\ge E$.

## All second sites are chosen together

Use a Haar $k$-frame. For $n=\lfloor .085d\rfloor$ pay for radius $.05$ on each of the first $n$ axes. The linear signal $\|x\|^2/2-f(x)$ recovers the exact pilot projection $m u$, $m\ge0$, with unit $u$ in that span (any pilot axis if $m=0$). Put $j=k-n$. In the remaining $j$ coordinates choose $v_0=\mathbf1/\sqrt j$ and $v_i=\sqrt\nu(\mathbf e_i-\mathbf1/j)$ for $1\le i\le j$, where $\nu=j/(j-1)$. These unit simplex vectors sum to zero, and $\sum_i v_iv_i^\top=\nu I$ on their $(j-1)$-plane. With $(a,b,c)=(.886,.45,.06)$, submit
$$
 x_i=a u+b v_0+c v_i,\qquad \|x_i\|^2=.991096 .
$$
Their average and differences recover all $j$ fresh directions, making total rank and paid count exactly $k$. Form
$$
 y_i=\psi_A^{-1}(\|x_i\|^2/2-f(x_i))-am,\qquad
 \widehat\ell=mu+\frac{\overline y}b v_0+\frac{1}{c\nu}\sum_i y_i v_i.
$$
Return $T_A(\widehat\ell)$. There are no auxiliary calibration calls.

Write $\ell=mu+g v_0+w$, $w$ in the simplex plane, $p=m^2$, $s=\|w\|^2$, $z_i=v_i^\top w$, $t=am+bg$, $t_i=t+cz_i$. The key exact identity is
$$
 \widehat\ell=\ell+qh,\qquad h=h_0v_0+h_\perp,\qquad
 h_0=\overline{D(t_i)}/b,\quad h_\perp=\frac1{c\nu}\sum_i D(t_i)v_i .
$$
In particular at $q=0$ **every** frame attains $M(P)$. A common offset costs only one coordinate. The variation in $D$ across the sites rescales the many fresh coordinates in $w$.

Everywhere on $[-1,1]$, $0\le D\le\psi_B-\psi_A<.19$ by the unit lower slope of A and direct substitution. Also $|D'|\le1$ by the two slope ranges. Subtracting $D(t)$ inside the simplex sum and using $\sum_i z_i^2=\nu s$ gives $\|h_\perp\|\le\sqrt{s}$ and $\|h\|<1.09$. The two objectives at $q$ and 0 differ uniformly on the ball by at most $.285q$, so the gaps differ by at most $.57q$. The 2.5-Lipschitz A gap and the Lipschitz action give on **all** frames
$$
 L_q(T_A(\widehat\ell))-M(P)\le (2.5\cdot1.5\cdot1.09+.57)q<5q\quad(q>0).
$$
This bound remains useful arbitrarily close to zero.

## Central frames and the limiting margin

Let $G$ be the event
$$
 .06\le p\le .11,\quad .45\le P\le .55,\quad |g|\le .04,\quad \max_i|z_i|\le .05 .
$$
All $t,t_i$ are in $[.195,.316]$. On that interval $D'=1.5/\sqrt{2.25-3.75(t-A)}-1$ and
$$
 0\le D<.04,\quad .14\le D'\le .35,\quad |D''|\le2.1,\quad |D'''|\le10 .
$$
Write $H=\|h\|^2$, $L=\ell^\top h$. Then $0\le h_0<.09$, $\|h_\perp\|\le.35\sqrt{s}$ and $.14s\le w^\top h_\perp\le.35s$ by subtracting the common offset as above. Since $.338\le s\le.49$, $L>0$ and $P+2L+H<1$. Thus $T_A(\widehat\ell)=\widehat\ell$ and the axial argument $P+qL$ is at least $E$. For $q>0$ the exact excess divided by $q$ is
$$
 F(P,H,L;q)=.280119625-P/2-\frac{.096141125(1-q)}{1+3q}
       +\frac q2(H-L)+1.5(P+qL-B)_+^2 . \tag{1}
$$

Put $p_*=.085$, $\beta=.415$, $t_*=a\sqrt{p_*}$, $u_*=D(t_*)/b$, $r=D'(t_*)$. The limiting values are
$$
 P_*=.5,\qquad H_*=u_*^2+r^2\beta\in(.025859,.025860),\qquad
 L_*=r\beta\in(.098633,.098634).
$$
Direct substitution (or squaring the positive radicals) gives $.0491675<u_*<.0491677$ and $.2376704<r<.2376706$. Write $F_*(q)=F(P_*,H_*,L_*;q)$. Its continuous derivative decreases since the piecewise second derivative is at most $-24\cdot.096141125/64+3L_*^2<0$. Yet $F_*'(1)>.0046$. Therefore
$$
 \sup_{0\le q\le1} F_*(q)=F_*(1)<-.001284 .
$$
Already, concentration of $p,P,g,\max_i|z_i|$ and the simplex identities imply convergence to these limits, uniformly in $q$ in (1). The global $5q$ bound then proves exact equality for sufficiently large finite $d$. The following estimates give an explicit threshold.

## A finite-dimension error bound

Write $\mathbb E_G Z=\mathbb E[\mathbf1_G Z]$ without renormalizing. The beta and coordinate tail bounds [derived here](exact_two.md) imply for $d\ge30{,}000$
$$
 \pi=\Pr(G^c)\le 2e^{-d(.025-1/d)^2}+2e^{-d(.05-.5/d)^2}
 +2e^{-(d-1).04^2/2}+d e^{-(d-1).05^2/2}<.001/d .
$$
Each term times $d$ decreases in this range. No independence between simplex coordinates is assumed.

The beta law for a rank-$i$ projection has mean $i/d$ and variance $2(i/d)(1-i/d)/(d+2)$. Using the ranks $n,k,j-1$ and the sphere coordinate fourth moment $3/[d(d+2)]$ gives
$$
 d\,\mathbb E[(p-p_*)^2]\le.156,\quad
 d\,\mathbb E[(P-.5)^2],\,d\,\mathbb E[(s-\beta)^2]\le.501,\quad
 d\,\mathbb E\left[\nu^{-1}\sum_i z_i^4\right]\le1.25 .
$$
Rounding the ranks and removing $G^c$ bounds $d|\mathbb E_G(p-p_*)|$, $d|\mathbb E_G(P-.5)|$, $d|\mathbb E_G(s-\beta)|$ by $1.001,.501,1.501$ respectively. Signs of $g$ and of the whole vector $w$ can each be flipped without changing $G$.

Set $\delta=t-t_*$. Since $m+\sqrt{p_*}\ge\sqrt{.06}+\sqrt{p_*}$ on $G$, we have $d\mathbb E_G(m-\sqrt{p_*})^2\le.55$. The identity $2\sqrt{p_*}(m-\sqrt{p_*})=p-p_*-(m-\sqrt{p_*})^2$, sign symmetry and $\mathbb E g^2=1/d$ yield
$$
 d|\mathbb E_G\delta|\le2.36,\qquad d\mathbb E_G\delta^2\le.64,\qquad
 d|\mathbb E_G(s\delta)|\le\beta\cdot2.36+\sqrt{.501\cdot.64}.
$$

Define $\Delta_0=h_0-u_*$, $\Delta_\perp=h_\perp-rw$, $\Delta=\Delta_0v_0+\Delta_\perp$.
Taylor expansion and $\overline z=0$ give
$$
 |b\Delta_0-r\delta|\le1.05(\delta^2+c^2s/(j-1)),\qquad
 b|\Delta_0|\le.35|\delta|+1.05c^2s/(j-1).
$$
Since $s/(j-1)\le1.2/d$ on $G$, these imply $d|\mathbb E_G\Delta_0|\le2.8$ and $d\mathbb E_G\Delta_0^2\le.78$.

For the other coordinates put $\eta_i=\int_0^1D'(t+\theta c z_i)\,d\theta$, so $\Delta_\perp=\nu^{-1}\sum_i z_i(\eta_i-r)v_i$. Then
$$
 |\eta_i-r|\le2.1(|\delta|+c|z_i|/2),\quad
 |\eta_i-r-D''(t_*)(\delta+cz_i/2)|
 \le10\delta^2+(10/3)c^2 z_i^2 .
$$
The simplex operator norm is $\sqrt\nu$, and $\mathbb E_G\sum_i z_i^3=0$. Consequently
$$
 \begin{aligned}
 d\mathbb E_G\|\Delta_\perp\|^2
 &\le2(2.1)^2(.49\cdot.64+c^2\cdot1.25/4)<2.78,\\
 d|\mathbb E_G w^\top\Delta_\perp|
 &\le 2.1(\beta\cdot2.36+\sqrt{.501\cdot.64})+10\cdot.49\cdot.64+(10/3)c^2\cdot1.25<6.42 .
 \end{aligned}
$$
In particular $d\mathbb E_G\|\Delta\|^2\le3.6$. Expand $H$ and $L$ around $u_*v_0+rw$, using Cauchy–Schwarz on $g\Delta_0$ and the triangle inequality in mean square for the last line below. Uniformly in $q$,
$$
 \begin{aligned}
 d|\mathbb E_G(H-H_*)| &\le 1.501r^2+2u_*\cdot2.8+2r\cdot6.42+3.6<7.1,\\
 d|\mathbb E_G(L-L_*)| &\le 1.501r+\sqrt{.78}+6.42<7.7,\\
 d\mathbb E_G\!\left[\big((P-.5)+q(L-L_*)\big)^2\right]
 &\le \left[(1+r)\sqrt{.501}+u_*+\sqrt{.55\cdot3.6}\right]^2<5.5 .
 \end{aligned}
$$
The squared positive part has a 2-Lipschitz derivative. In (1), the linear coefficients of $P-.5$ and $L-L_*$ at the limiting point have magnitude at most $.5$, as does the coefficient of $H-H_*$. Hence
$$
 \mathbb E_G F\le (1-\pi)F_*(q)+
 \frac{(.501+7.1+7.7)/2+1.5\cdot5.5}{d}
 \le (1-\pi)F_*(q)+16/d .
$$
Adding $5\pi$ for exceptional frames leaves the expected excess divided by $q$ below $-.0007$ for every $d\ge30{,}000$. At $q=0$ the equality is pathwise. Haar symmetry makes both conclusions uniform over every fixed orientation.
