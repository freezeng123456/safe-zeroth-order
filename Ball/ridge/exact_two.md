# Two responsive values attain the noiseless minimax bound

On the [continuous profile family](continuum.md), for $k=\lfloor d/2\rfloor$ and **every $d\ge120{,}000$**, two successive responsive values after $k-2$ fixed pilots attain the exact minimax risk. The worst profile is $q=0$. The dimension threshold is sufficient and conservative.

Solver (archived path `exact_two.py`) · Simultaneous pair (archived path `pair_sim/README.md`) · Single-site lower bound (archived path `exact_one.md`) · [Mixed-site rule at 128 dimensions](retained/README.md)

Use exact real arithmetic, initial value zero at zero and no error. The unknown unit vector $e$ and $q\in[0,1]$ are fixed before private randomness. Use $k$ paid sites and an output in the unit ball. Write $h=1.5$, $A=.233$, $E=A+1/6$, $B=.541$, $C=h+3B=3.123$ and
$$
 \psi_A(t)=ht-1.5[(t-A)_+^2-(t-E)_+^2],\qquad
 \psi_B(t)=ht-1.5(t-B)_+^2,\qquad
 G=\psi_B-\psi_A .
$$
The objective is $\|X\|^2/2-\psi_q(e^\top X)$ for $\psi_q=\psi_A+qG$. Let $L_q(X)$ denote its clean gap. Use $L_A,L_B$ for the two endpoint gaps. Completing the square at the global minimizer gives the [interpolation identity](continuum.md)
$$
 L_q=(1-q)L_A+qL_B-J(q),\qquad
 J(q)=.096141125\,q(1-q)/(1+3q).
$$

## Lower bound and equality target

For a projected vector $Y$, let $T(Y)$ first clip $Y$ to the unit ball, giving $Y_0$, then return
$$
 T(Y)=Y_0 \min\left(h,\max\left(1,\frac{h+3A}{1+3\|Y_0\|^2}\right)\right).
$$
For a true projection this is the restricted A optimum, by solving $X=\psi_A'(Y^\top X)Y$ on each slope segment. Its length is at most one. The map is $1.5$-Lipschitz since both its radial and transverse derivatives have magnitude at most $1.5$ on each segment, and clipping is nonexpansive.

With uniform $e$ and $q=0$, give the learner one exact coordinate of $e$ per paid query in the fresh Gram–Schmidt direction, padding any dependent query with a fresh coordinate. This simulates the replies. The residual is conditionally uniform after every observation, so the squared length $P$ of the final projection $Y$ has the $\mathrm{Beta}(k/2,(d-k)/2)$ law. Conditional Jensen and removing the output orthogonal to the frame give the [usual lower bound](convexity.md)
$$
 R_A(d)=\mathbb E L_A(T(Y)).
$$
The expression uses $e^\top T(Y)=Y^\top T(Y)$. This rank-$k$ genie is a lower-bound experiment. **The actual policy pays for all $k$ values and receives no extra coordinates.** Its sites span $k$ directions on every run. On some runs it chooses to use only the pilot direction in its output.

## A second measurement only needs to resolve rare ambiguities

Use a Haar orthonormal $k$-frame. Read at radius $.2$ on the first $k-2$ axes. The linear portion recovers the pilot projection $m u$ exactly, with unit $u$ in the pilot plane and $p=m^2$. If $m=0$ choose the first axis. Denote the last axes by $v,w$, their true coordinates by $g,z$, and $Y=m u+g v+z w$, so $P=p+g^2+z^2$. The learner observes $D(x)=\|x\|^2/2-f_q(x)=\psi_q(e^\top x)$ at each paid site.

* If $p\notin[.485,.515]$, use $.2v,.2w$ to recover $g,z$ and return $T(Y)$.
* Otherwise read $x_1=.87u+.48v$, and set $\hat g=(\psi_A^{-1}(D(x_1))-.87m)/.48$. If $|\hat g|\le.028$, read $.2w$ to recover $z$ and return $T(m u+\hat g v+z w)$.
* For $|\hat g|>.028$ read $x_2=.95u+.0001w$. Put $a=.95m$ and
$$
 \hat q=\operatorname{clip}_{[0,1]}\frac{D(x_2)-\psi_A(a)}{G(a)} .
$$
If $\hat q<.0125$, set $\hat z=(\psi_A^{-1}(D(x_2))-a)/.0001$ and return $T(m u+\hat g v+\hat z w)$. Otherwise return $s(\hat q)u$ for
$$
 s(t)=m\frac{1+(C-1)t}{1+3pt}.
$$

The inverse uses the linear extension of A after $E$. On $[-1,1]$, $0\le G\le.154$. In the last branch $G(a)\ge.15$ and $\psi_q$ is $1.5$-Lipschitz, so
$$
 |\hat q-q|\le.001 |z|.
$$
In particular $q=0$ always returns $T(Y)$, even when the first reading causes a false alarm. The radii satisfy the ball constraints, since $s$ increases from $m$ to $Cm/(1+3p)<.91$.

## The central event pays for the exceptional runs

Consider $.485\le p\le.515$ and $|g|,|z|\le.02$. Here $T(Y)=Y$, $L_A(Y)=(1-P)/2$, and
$$
 \hat g=g+D_1 q,\qquad D_1=G(.87m+.48g)/.48\in[.28,.305].
$$
This follows by substitution since the axial argument is above $E$ and $\psi_A$ has slope one there.

**No second mixed site.** Then $q\le(.028+.02)/.28<.172$. The output is $X=Y+D_1qv$ since its squared norm lies in $[.485,.517]$. Both $P$ and $e^\top X$ are in $[E,B]$, where $\psi_A'=1$ and $\psi_B'=1.5$. Thus
$$
 L_q(X)-L_A(Y)
 =q(.280119625-P/2)-J(q)+q^2(D_1^2-gD_1)/2
 \le -.005q .
$$
For the inequality use $P\ge.485$, $J(q)\ge.052q$ and $(D_1^2-gD_1)/2\le.05$.

**Second mixed site.** Then $q>(.028-.02)/.305>.025$ and $|\hat q-q|\le.00002$, so the output is $s(\hat q)u$. For any length between $m$ and $Cm/(1+3p)$, A is on its linear tail and B is bounded above in gap by replacing $(t-B)_+^2$ with $(t-B)^2$. The two quadratic gaps have minima
$$
 B_A(p)=(1-p)/2,\qquad B_B(p)=C^2(1-p)/[8(1+3p)]
$$
at the two endpoint lengths. Their mixture is minimized at $s(q)$. Completing the square gives
$$
\begin{aligned}
 L_q(s(\hat q)u)-L_A(Y)
 &\le (g^2+z^2)/2-q(B_A(p)-B_B(p))-J(q)\\
 &\quad +\frac{p(C-1-3p)^2}{2(1+3p)}\frac{q(1-q)}{1+3pq}
 +\tfrac12(1+3pq)(s(\hat q)-s(q))^2 .
\end{aligned}
$$
On this interval $B_A-B_B>.0017$, the coefficient before $q(1-q)/(1+3pq)$ is below $.045$, and $|s'|\le.5$. The first two bounds follow at $p=.485$ by differentiation. The last squared error costs less than $10^{-9}$. The net saving per $q(1-q)$ is at least
$$
 \frac{.096}{1+3q}-\frac{.045}{1+1.455q}
 \ge\frac{.051}{(1+3q)(1+1.455q)} .
$$
This exceeds $.020$ up through $q=.25$ and stays positive thereafter. For $q\le.25$ the total saving is at least $.025(.0017+.75\cdot.020)=.0004175$. For $q\ge.25$ the endpoint difference alone saves $.000425$. Losing both fresh coordinates costs at most $.0004$ here. Thus both central branches satisfy
$$
 L_q(X)-L_A(Y)\le -10^{-5}q .
$$

**Exceptional runs.** A constant charge would fail arbitrarily close to $q=0$. Instead, on every run returning an A action the decoded coordinate vector differs from $Y$ by at most
$$
 .154 q \sqrt{.48^{-2}+.0001^{-2}}<1541 q
$$
by the unit Lipschitz constant of $\psi_A^{-1}$. Applying $T$ and the $2.5$-Lipschitz A gap, then using $L_q(X)\le L_A(X)+8q$, gives $L_q(X)-L_A(T(Y))\le10^4 q$. For the other output, $\hat q\ge.0125$ implies $q\ge.0115$, so the same bound follows from the global gap bound $8$ by smoothness.

The pilot fraction has beta parameters $(k-2)/2,(d-k+2)/2$. Its mean $r$ differs from $1/2$ by at most $2.5/d$. For either tail at $t$ apply the exponential moment bound to $(1-t)U-tV$ for independent chi squares with $k-2,d-k+2$ degrees of freedom. Optimizing the exponent gives
$$
 \Pr(\text{tail at }t)\le
 \exp\left[-\tfrac d2\left(r\log(r/t)+(1-r)\log((1-r)/(1-t))\right)\right]
 \le e^{-d(r-t)^2}.
$$
The last inequality follows by differentiating twice in $r$. For a fresh coordinate the Gaussian representation gives $\Pr(|g|>x)\le2(1-x^2)^{(d-1)/2}$ by conditioning on the other $d-1$ squared Gaussians and using the Gaussian tail bound. The same holds for $z$. The exceptional probability is therefore at most
$$
 2e^{-d(.015-2.5/d)^2}+4e^{-(d-1).02^2/2}<2\cdot10^{-10}
$$
throughout the stated range. Combining the bounds gives expected risk at most $R_A(d)-7\cdot10^{-6}q$ for every fixed orientation and profile. Equality at $q=0$ proves the claim.

The implementation uses floating point. Its dense frame wrapper is for modest dimensions. The three-coordinate routine permits checks at large $d$ by sampling the pilot norm and the last two spherical coordinates and supplying a scalar value callback. The theorem uses exact observations and does not supply a stability guarantee for positive noise.
