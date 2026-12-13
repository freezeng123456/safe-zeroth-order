# Independent counterexample to the frozen pilot

At every gap $D/T^2\le\Delta\le D$, the frozen pilot can have success probability **below 0.00038**. This disproves the sufficient angle target. It leaves the actual performance of the final two queries open.

## Fixed objective and causal errors

Use the [protocol](protocol.md) constants $D=0.02592$, $T=1.0001$, $\delta=0.02/\sqrt{128}$ and $R^2=\delta\sqrt{127}/1.5$. Fix orthogonal unit vectors $e,h$ before the Haar frame is drawn and put $s=\sqrt{2\Delta}$. Take
$$
 f(x)=\tfrac12\|x\|^2-s e^\top x+\tfrac32(|h^\top x|-0.05)_+^2,
 \qquad \epsilon(x)=\delta\operatorname{sign}(e^\top x).
$$
Here $\operatorname{sign}(0)=0$. The added term is convex with 3-Lipschitz gradient since its scalar derivative is three times the residual from projection onto $[-0.05,0.05]$. Thus $f$ is globally 1-strongly convex and 4-smooth. We have $y(0)=0$, $x^*=-\nabla f(0)=se$ and the initial gap is $\Delta$. The target vector equals $se$ for every mixture weight. Errors use only the current point and the fixed objective.

## Probability bound

Write $u_i=e^\top w_i$, $Q=\sum_{i=1}^{31}u_i^2$, $t=\|u\|_1/\sqrt{31Q}$ and $b=\sqrt{31}\delta/(Rs)\in(0.375,0.376)$. The nonlinear term cancels in each pair. After dividing by $s$, the reported descent coefficients are $u_i-b\operatorname{sign}(u_i)/\sqrt{31}$. Except on null sets their normalized proposal has cosine
$$
 C=\frac{Q-b\sqrt Q\,t}{\sqrt{Q-2b\sqrt Q\,t+b^2}}.
$$
Haar invariance gives $Q\sim\mathrm{Beta}(15.5,48.5)$ independently of $u/\sqrt Q$, uniform on $S^{30}$. Success requires $Q\ge 0.36$ by projection. On that range put $r=\sqrt Q$ and $z=r-bt>0$. Then $C=rz/\sqrt{z^2+b^2(1-t^2)}$ increases in $r$, decreases weakly in $b$, and its derivative in $t$ has the sign of $rt-b$. Thus for $Q\le0.447$ and $t\le0.9$ it suffices to test $Q=0.447$, $b=0.375$, $t\in\{0,0.9\}$. Both cosines are below $0.60$.

For $z_0=0.9$, a union over the $2^{31}$ unit sign vectors gives
$$
 \Pr(t>z_0)\le H=
 2^{31}\frac{\Gamma(15.5)}{\sqrt\pi\,\Gamma(15)}
 \frac{(1-z_0^2)^{15}}{30z_0}.
$$
This integrates the one-coordinate density using $1\le x/z_0$ on the cap. For $q\in\{0.36,0.447\}$, the tangent to the log beta density and $\sqrt{q(1-q)}\le1/2$ give
$$
 \Pr(Q\ge q)\le U(q)=
 \frac{q^{14}(1-q)^{47}}{2\,\mathrm{B}(15.5,48.5)\,[47.5/(1-q)-14.5/q]}.
$$
By independence,
$$
 \Pr(C\ge0.60)\le U(0.447)+H U(0.36)<0.000379801<0.00043.
$$

Run `python3 critic_certificate.py` here. The [certificate](critic_certificate.py) uses rational arithmetic and rounds $\pi$ down to $3.14159$. The [log](critic_certificate.log) gives the resulting bounds. No benchmark data entered the argument.
