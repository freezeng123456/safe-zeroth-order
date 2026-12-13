# One bit selects where to measure the second axis

Take the [specified family](lower.md), scaled by 2.5, and even $d\ge20{,}000$. Errors may be chosen after seeing each site, subject to $|\epsilon|\le c/\sqrt d$. With $F=f/2.5$, $b=.006$ and $R=.36^2-.33^2/7$, three batches attain expected **normalized** gap at most
$$R-\tfrac12 b^2 C,\qquad C=.250\ \text{for exact values},\qquad C=.230\ \text{for }0\le c\le10^{-5}.$$
All constants below have [rational checks](upper.py). The full-class assumptions apply to the objectives, but the algorithm and comparison use knowledge of this family.

## Rule

Use a private Haar frame, $k=d/2,\ n=\lfloor .17d\rfloor,\ j=k-n-1$. Use its first $k$ coordinates as the plane $P$, decomposed into the pilot plane $P_0$ of dimension $n$, unit vectors $l,v$ and a plane $Q$ of dimension $j-1$. Use the same notation for orthogonal projections. Choose a regular unit simplex $(w_s)_{s=1}^j$ in $Q$, so $\sum_s w_s=0$ and $\sum_s w_sw_s^\top=jQ/(j-1)$. A reading at $x$ gives
$$Y(x)=\|x\|^2/2-y(x)/2.5=\psi(t)+bH(t)\chi(z)+\epsilon',\qquad |\epsilon'|\le.4c/\sqrt d.$$

1. Probe the pilot axes at .14. Divide $Y$ by $.14\cdot.642$ to recover $\hat u$ estimating $u=P_0e$. Stop with zero if $\|\hat u\|<.37$. Otherwise set $\hat A=\hat u/\|\hat u\|^2$.
2. Probe $.25\hat A+.05l$. Pick the closer $\psi_i(.25)$ to the observed $Y$. Retain just this bit for choosing the next sites. For the final output, invert $\psi_i$ on $[.24,.26]$ with clipping, subtract .25 and divide by .05 to obtain $\hat e_l$.
3. With $a=2T$ from the decoded branch, $g=.18,\ h=.04$, probe the $j$ sites $T\hat A+gv+hw_s$ simultaneously. Write $\bar Y$ for their mean. Output
$$
 X=a(\hat u+\hat e_l l)+\frac{\bar Y-\psi_i(T)}{g}v+
 \frac{j-1}{jh}\sum_s Y_s w_s.
$$

Replace infeasible outputs by zero. Ties use branch 1. Pad early stops with zero queries. All sites are in the ball since $.36^2/.37^2+g^2+h^2<1$. The free reading at zero is exact on this family. The marker and the common component of the simplex each retain one independent direction.

## Typical event and stability

Keep the function fixed. Analyze a uniform orthonormal pair in frame coordinates, allowing arbitrary bounded errors on every realization. Write $p_0=\|u\|^2,\ p=\|Pe\|^2$. Work on $G$ given by
$$
p_0\ge.14,\quad |p-.5|\le.035,\quad
\|Qe\|^2,\|Qr\|^2\le D=.37,\quad
|e^\top l|,|e^\top v|,\max_s|e^\top w_s|\le.06.
$$
The complement has probability below $6\cdot10^{-11}$. For a squared projection onto a fraction $z$ of the dimensions, the one-sided beta bound at $x$ is $\exp[-d\,{\rm KL}(z\|x)/2]$ by the chi-square moment method in the [lower proof](lower.md). The pilot tail uses $z\in[.16995,.17]$ and $\mathrm{KL}(z\|.14)\ge(.02995)^2/(2\cdot.17\cdot.83)$. Use $\mathrm{KL}\ge2(z-x)^2$ for the other projections. The coordinate tail is $2\exp(-.06^2d/2)$ for each of at most $2+.33d$ axes or simplex sites. These bounds decrease on the stated range.

Put $A=u/p_0$. We have $\|\hat u-u\|\le1.84c$ and $\|\hat u\|\ge.37$. Inversion satisfies $\|\hat A-A\|=\|\hat u-u\|/(\|\hat u\|\|u\|)$. The marker's axial error due to the pilot is at most $1.25c$ and the last center moves by at most $1.8c$ axially and $4.82c$ in norm. Indeed the axial change for any coefficient $m$ is $m|(u-\hat u)^\top\hat u|/\|\hat u\|^2$, while the full bound follows by inversion. Thus the marker is within .0031 of .25 in axial coordinate, outside both supports. The clean separation at .25 is .00678, more than twice the possible displacement of either reading, so the bit is right. All final axial coordinates remain within .014 of $T$, on the linear piece of $\psi$.

Let $X_c,X_0$ denote the pre-filter actions for the noisy and exact rules on this tape. The norms of $(X_c-X_0)$ on $(P_0,l,v,Q)$ are bounded by
$$
 c(1.34,\ 18.2,\ 7.6,\ 8.3),\qquad \|X_c-X_0\|\le22c.
$$
The marker inversion has slope at most $1/.6$. On the last sites the linear signal changes by at most $.72\cdot1.8c$ and the nonlinear component by at most $.011\cdot4.82c$, since $b\sqrt{1+1.4^2}<.011$. Include $.4c/\sqrt d$ before dividing by $g$ for the common component. For $Q$, subtract the change at the common center from the change at each site before inversion. With $U=(e,r)$ the mixed difference has magnitude at most $.6\cdot4.82c\cdot h\|U^\top w_s\|$ by the signal Hessian bound. The simplex synthesis matrix has norm $\sqrt{(j-1)/j}$ after the factor $(j-1)/j$, and the sum of squared projected lengths is $j(\|Qe\|^2+\|Qr\|^2)/(j-1)$. The resulting bound is $.6\cdot4.82c\sqrt{2D}+.4c\sqrt{.33}/h$. This calculation allows fully correlated errors.

## Decoder error at exact values

For a random scalar or vector $V$ write $\|V\|_{(p)}=(E[1_G\|V\|^p])^{1/p}$ with no renormalization. Compare to $Y_*=aPe+bQr$. We claim
$$\|(X_0-Y_*)/b\|_{(2)}\le.117.$$

Write $t_c=T+g e^\top v,\ z_c=r^\top(TA+gv)$. Conditional on $e$, $r$ is spherical in $e^\perp$, and on the pilot event the center has squared length below .96. Its second and fourth moments in $z_c$ are bounded by $\sigma^2$ and $3\sigma^4$ with $\sigma^2=.96/(d-1)$, integrating over all $r$ to bound nonnegative costs. Taylor expansion of the signal around that center has remainder at most $.3 h^2\|U^\top w_s\|^2$ per site. The fourth moment of $\|U^\top w_s\|$ is $8/[d(d+2)]$. Therefore the common-axis error divided by $b$ is bounded in RMS by
$$\sigma/g+.3h^2\sqrt8/(gbd)<.039.$$

In $Q$ the linearized estimate divided by $b$, after subtracting the known clean component $aQe/b$, is $H'(t_c)\chi(z_c)Qe+H(t_c)\chi'(z_c)Qr$. Put $J=4/w^2$ for $w=.03$. Use $|H'|\le J|t-T|,\ 1-H\le J(t-T)^2/2$. For a variable $Z$ with fourth moment at most $3s^4$, the RMS of $(|Z|-v_0)_+/.024$ is at most
$$B_2(s,v_0)=\sqrt3s^2/(4v_0\cdot.024)$$
by $(x-v_0)_+\le x^2/(4v_0)$. The $Q$ error divided by $b$ is thus bounded by
$$
 .61[B_2(\sigma,.009)+(J/2)\sqrt3 g^2/d+Jg\sigma/\sqrt d]
 +(.3h/b)\sqrt{.33\cdot 8/d}<.110.
$$
Here $\sqrt D<.61$ and the last term uses simplex synthesis on the remainders. Orthogonality gives the claim. For feasibility, pointwise on $G$ the common nonlinearity contributes at most $b\cdot.021/g$, and the $Q$ contribution from the nonlinearity has norm at most $b(1.4+1)\sqrt D$ by comparing each site to the center and using $|H'\chi|\le1.4$. The remaining linear action is $aPe$. These bounds and $22c$ imply that no filter is used on $G$.

## Loss comparison

Along $aPe+s bQr,\ 0\le s\le1$, put
$$
 W=e^\top Qr,\quad Z=a\,r^\top Pe,\quad
 t_s=ap+s bW,\quad z_s=Z+s b\|Qr\|^2 .
$$
All such $t_s$ lie on the plateau by $.72\cdot.035+bD<.03$. With $q=1/(2\sqrt{d-1}),\ S=.72q$, the RMS of $W$ is at most $q$ and that of $Z$ at most $S$. Fourth moment bounds are $3q^4$ and $3S^4$ since for any orthogonal projection $B$ one has $\|(I-ee^\top)Be\|^2\le1/4$. From the beta moments of $p$ we get
$$
 \|t_s-T\|_{(2)}\le T_2=.72/\sqrt{2d}+bq,\quad
 \|t_s-T\|_{(4)}\le T_4=3^{1/4}T_2,\quad
 \|z_s\|_{(4)}\le Z_4=3^{1/4}S+bD.
$$
Write $M=JT_4 Z_4<.119$, so $\|H'(t_s)\chi(z_s)\|_{(2)}\le M$.
With $v_0=.009-bD>0$ use $1-\chi'(z_s)\le (|Z|-v_0)_+/.024$. In addition to $B_2$, the first moment bound is $B_1(S,v_0)=(27/256)3S^4/(v_0^3\cdot.024)$ by maximizing $(x-v_0)_+/x^4$.

At $aPe$ the normalized gap on $G$ is $R+a^2(.5-p)/2-bH(ap)\chi(Z)$. The last term integrates to zero on $G$ under $r\mapsto-r$. Moving to $Y_*$ adds
$$
 b^2\left[-\tfrac12\|Qr\|^2+
 \int_0^1\big((1-H(t_s)\chi'(z_s))\|Qr\|^2-H'(t_s)\chi(z_s)W\big)\,ds\right].
$$
The integral's expectation with indicator is at most
$$ D[(J/2)T_2^2+B_1(S,v_0)]+qM<.012 .$$

At $Y_*$ the gradient projected onto $P$ and divided by $b$ equals $Qr-H(t_1)\chi'(z_1)Pr-H'(t_1)\chi(z_1)Pe$. Its component RMS bounds on $(P_0,l,v,Q)$ are $(.533,.015,.015,.114)$. Indeed use $\sqrt{.17}+M$ on the pilot, $1/\sqrt d+.06M$ on each single axis, and on $Q$ use
$$ .61[M+(J/2)T_4^2+B_2(S,v_0)]<.114 .$$
The combined RMS on $(v,Q)$ is at most $\sqrt{.015^2+.114^2}<.115$. For the numerical bound we may also use the sharper combined estimate on the decoder inner product
$$.039\cdot.015+.110\cdot.114<.0132.$$

Smoothness of $F$ bounds the extra loss at $X_c$ above $Y_*$ in units of $b^2$ by the decoder inner product, the gradient inner product for the noise, and $.8(.117+22c/b)^2$. All uses of RMS here are Cauchy–Schwarz, without independence. For the noise inner product use the dot product of the component bounds times $c/b$. Restoring the two baseline moments $Ep=.5$ and $E\|Qr\|^2=(j-1)/d\ge.3299$ and allowing arbitrary loss on $G^c$ costs at most $4\Pr(G^c)$ by 1.6-smoothness and feasibility. Substitution proves the stated claims.
