# The fixed-batch rate for local progress

Let $G_B$ be the best worst expected fractional decrease with one private batch of $\lfloor d/2\rfloor$ queries. Require pathwise safety throughout the [unit-ball game](../README.md). Only the scored cases have initial gap $\Delta\in[D,2D]$ with $0<D\le .1$. Put $\epsilon=\delta/D$ and $a=d\epsilon$. Then
$$
 -\log G_B=\Theta(a)\quad(1\ll a\ll d),\qquad
 \log G_B=-(3/2+o(1))a\quad(\log d\ll a\ll d).
$$
The second result also gives the sharp exponent for strict movement probability. This adapts the earlier [fixed-batch proof](../safety.md) and [common oracle](../threshold.md) to fractional progress. In the earlier absolute worst-gap comparison the hard function had a large initial slope. Here the worst slope has the smallest magnitude allowed by the gap.

Normalize $z=x/\sqrt D$ and divide function values by $D$. The error limit becomes $\epsilon$. The normalized site and output radius is $1/\sqrt D$. All estimates below are uniform in $D$.

## Order for the full range

For achievability use a Haar frame with one forward probe per direction at original radius $h=\sqrt{8\delta/3}$. For each observed $Y_i$ put $s_i=1.25h-Y_i/h$, $E=.75h+2\delta/h=\sqrt{6\delta}$. Soft-threshold $s_i$ at $E$ to get $w_i$. Return $\sum w_i v_i/4$. Each nonzero coefficient has the sign of the corresponding negative derivative and no greater magnitude. Thus the answer is legal, with decrease at least $\sum w_i^2/8$. Also $|w_i|\ge(|\nabla f(0)^\top v_i|-2E)_+$. Since $\|\nabla f(0)\|\ge\sqrt{2D}$, the event $|u^\top v_i|\ge 3\sqrt{3\epsilon}$, where $u$ is the unit gradient direction, guarantees $|w_i|\ge E$. Its probability is at least $e^{-O(a)}$, by integrating the sphere density over a further interval of width $1/\sqrt d$. Summing over directions gives the claimed lower order. No independence of the errors or directions is used.

For the converse use the normalized quadratic $1.25\|z\|^2-\sqrt5\,u^\top z$ with $u$ uniform and give exact reports. This has normalized gap one. For a fixed tape include zero in its fixed sites. Choose $v$ to satisfy $|v^\top(z_i-z_j)|\le(\sqrt\epsilon/10)\|z_i-z_j\|$ on every chord. The data $z_i\mapsto-\sqrt5\,v^\top z_i$ have Lipschitz constant $\sqrt{\epsilon/20}$. By the [smoothing lemma](../safety.md#2-a-smooth-alternative-explanation-of-a-batch), a function $H$ with 1-Lipschitz gradient, value and gradient zero at zero, fits these data to error at most $\epsilon/2$. Thus
$$
 1.25\|z\|^2-\sqrt5(u-v)^\top z+H(z)
$$
fits the original record. If $\|u-v\|\le1$ the minimizer is legal by strong convexity and $D\le.1$. Safety forces the normalized output norm to be at most $2\sqrt5\|u-v\|$. Hence the fractional gain is at most $10\|u-v\|$, also true when this distance exceeds one. As in [the chord bound](../chords.md), project a standard Gaussian onto the chord slabs at threshold $\sqrt a/20$, then divide by its original norm if that norm exceeds $\sqrt d/2$ and take zero otherwise. This gives $\mathbb E\|u-v\|\le C e^{-\Omega(a)}$. The objective was sampled independently of the tape. Averaging proves the bound.

## Leading exponent above logarithmic dimension

The [antipodal pair](upper_audit.md#two-calls-attain-the-exponent) gives the lower bound with leading coefficient $3/2$ whenever $a\gg\log d$. Its proof requires this weaker condition only. Here are the details of the matching fixed-design converse.

Use $P=I-uu^\top$, $Q(z)=1.25\|z\|^2-.75(u^\top z)^2$ and $F(z)=Q(z)-g u^\top z$ with $g=\sqrt2$. Its normalized gap is one and its actual minimizer has norm $\sqrt{2D}$. Fix $0<b<3$, $T=\sqrt{b\epsilon}$ and $b/2<M<3/2$. Let $C$ be the odd function with $C(0)=0$, $C'(s)=(gT-M|s|)_+$. Then $|C|\le g^2T^2/(2M)$. Take a smooth radial cutoff $\chi$ equal to one through radius 1 and zero after 2. Report
$$ Y(z)=F(z)+\tfrac12\chi(\|z\|/(RT))C(u^\top z/T). $$
The error is bounded by $b\epsilon/(2M)<\epsilon$ for every site, with $R$ a large fixed constant. This oracle can be fixed before the tape.

Choose a small fixed $\xi>0$. Except with probability at most $\exp[-(b/2-o(1))a]$, there is a decomposition $u=v+w$ with $\|w\|\le T$ and $|v^\top y|\le \xi T\|y\|$ on all chords $y$. Indeed the standard Gaussian violates the chord slabs of threshold $\xi\sqrt{ba}/2$ with probability at most $O(d^2)e^{-\Omega_\xi(a)}$. The distance to those slabs has mean $o(1)$ by Cauchy–Schwarz, so Gaussian concentration bounds the probability that it exceeds $(1-\epsilon^{1/4})\sqrt{ba}$ by the displayed rate. The probability the Gaussian norm drops below $(1-\epsilon^{1/4})\sqrt d$ is $e^{-\omega(a)}$. Normalize the projected vector by the original norm.

On this event, for $\nu=(1.5-M)/2$, smooth the data
$$ Pz_i\longmapsto-g(u^\top z_i-w^\top Pz_i) $$
on $u^\perp$. Their Lipschitz constant is $O((\xi+T)T)$ because $|u^\top y|\le(1+\xi)T\|y\|$ and $\|Py\|\ge\|y\|/2$ on all chords. The same smoothing lemma gives zero initial value and gradient, gradient Lipschitz constant $\nu$ and uniform residual $O((\xi+T)^2T^2/\nu)$. Call the resulting function $H$. The alternative
$$
 Q(z)+H(Pz)-g w^\top Pz+
       \chi(\|Pz\|/(RT)) C(w^\top Pz/T)
$$
is minimized at zero. Indeed the linear terms in the initial gradient cancel. Curvature on the $u$ axis is one, while the last term has Hessian norm on $u^\perp$ at most $M+O(1/R)+O(1/(MR^2))$. Take $R$ sufficiently large. At any site the last term differs from the full bias $2(Y-F)$ by $O_{M,R}((\xi+T)T^2)$, since either cutoff being active implies $\|z\|\le4RT$ and the difference between the two scalar arguments of $C$ is at most $(\xi+(1+\xi)T)\|z\|$. With $\xi$ sufficiently small and then $\epsilon\to0$, the total error versus the report is strictly less than $\epsilon$. The stationary alternative forces zero output. Strict slack also permits the countable approximation in the earlier proof for almost-sure safety. The exceptional probability gives the exponent on letting $b$ approach 3.
