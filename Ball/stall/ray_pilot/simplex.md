# A simplex recovers a useful direction on both obstruction families

At $d=128$, $D=.02592$, $T=1.0001$, $\gamma=\sqrt{2D}$ and $\delta=.02/\sqrt{128}$, spend 62 calls on a regular simplex and two on the [certified ray](../ray.md). Use the [full safety model](../window.md#game). Allow all objectives for gaps below $D/T^2$. In the remaining window $[D/T^2,D]$ score the union of two families, with arbitrary orientation and any offset consistent with the free report.

* The [masked shell](shell.md#global-objective) defeats the .00043 alignment target for every [fixed 62-site design of rank at most 31](blocks.md) and for [adaptive orthogonal pairs](raw.md). 
* The [scored cone](../double_cone.md#global-extensions) gives an expected-gap lower bound against every protected fixed batch of 64 sites, of any rank.

For a dimensionless member $f$ with minimizer $u$, set $F(X)=F(0)+s^2 f(X/s)$ for $s=\sqrt{2\Delta}$ unknown to the algorithm. For both families $-\nabla F(0)=X_*=su$, so the requested mixture points along $u$.

| Pilot | Uniform probability of cosine at least .60 on the shell | On the scored cone |
|---|---:|---:|
| Rank-61 simplex | > .00548 | > .071 |
| Fixed rank through 31 | < .000427 on some instance | No bound needed |

The simplex plus ray saves more than $.0000946D$ from the ceiling in worst expected gap over this union. Every protected fixed design saves below $.0000073D$ in the same comparison. Even relaxing fixed designs to safety in expectation at stationary starts bounds their saving below $.000044D$. This is a separation in **expected gap** from fixed designs and a separate **angle** obstruction at low rank. The proof does not give a lower bound on the actual decrease from a low-rank pilot and ray. The full smooth score class is still open.

[Algorithm](simplex.py) · [Rational certificate](simplex_check.py) · [Log](simplex_check.log).

## Inverting a shared angular profile

Let $A$ have as columns the 62 unit vertices of a Haar-oriented centered regular simplex. Its span $S$ has projection $P$, $A{\bf1}=0$ and $AA^\top=(62/61)P$. Read $y_i$ at $R A_i$ with $.999999\le R\le1$. Define
$$
 \psi(z)=-1.25z+1.1\sqrt{1-z^2}.
$$
Find the minimizer $x$ of
$$
 \sum_i \left[y_i x_i-R\gamma\int_0^{x_i}\psi(t)\,dt\right]
 \quad\text{subject to }\quad {\bf1}^\top x=0,\quad |x_i|\le .38 .
$$
Bisection on a common multiplier suffices since $-\psi'\ge m_0=1.25-1.1(.38)/\sqrt{1-.38^2}>.798$. Normalize $\hat a=(61/62)Ax$ to obtain $v$, falling back to the first column if zero. Use $v$ for the last two calls in [the ray test](../ray.md#the-test) with $m=.60$, scale $\gamma/T$.

If $z'$ is feasible and $y_i=C_0+R\gamma\psi(z'_i)+e_i$, optimality and strong monotonicity give
$$
 R\gamma m_0\|x-z'\|^2\le -e^\top(x-z'),\qquad
 \|\hat a-(61/62)Az'\|\le \sqrt{61/62}\,\|e\|/(R\gamma m_0).
$$
The cancellation of $C_0$ is exact. The bound is deterministic and permits errors chosen using all previous readings.

For the shell let $z=A^\top Z$ and $t_i=h^\top A_i/\sqrt{1-z_i^2}$, where $u=.8Z-.6h$ with $Z,h$ orthonormal. If $|z_i|,|t_i|\le .38$ for every site, the normalized transverse radius $r_i=R\sqrt{1-z_i^2}/s$ exceeds $r_1$. The [outer calculation](shell.md#a-radial-interval-for-r75) has $\lambda_0=1$, zero lower loss and zero upper excess. Thus the exact clean readings equal a constant plus $Rs\psi(z_i)$. Use $z'=z$. With $\|\psi\|_\infty\le1.575$ on this interval,
$$
 \|\hat a-PZ\|\le
 \frac{\sqrt{61}}{m_0}\left(\frac{\delta}{R\gamma}+1.575(1-1/T)\right)<.08 .
$$

For the scored cone set $Z=u$, $z=A^\top u$. If every $|z_i|\le .38$, the normalized sites satisfy the scalar cone formula and $r+kt$ is above its last transition. The clean readings equal a constant plus $Rs[-.9z_i+(20/23)\sqrt{1-z_i^2}]$. Use $z'=.72 z$. The two linear terms match. After removing the constant, the difference between this profile and $\psi(.72z_i)$ has magnitude at most $.167z_i^2$, by rationalizing the square roots. Since $\|(z_i^2)_i\|\le .38\sqrt{62/61}$ the preceding error bound increases by at most $.167(.38)/m_0$. Thus $\|\hat a-.72Pu\|<.16$.

## Alignment in the presence of the hidden coordinate

Let $p=\|PZ\|^2$, $v_0=PZ/\sqrt p$. For the shell define $X=h^\top v_0/\sqrt{1-p}$, $U=\|\Pi_{S\cap Z^\perp} h\|$. Degenerate cases have measure zero. In the random frame, conditional on $Z$, $h$ is uniform in $Z^\perp$. Then $X$ is a coordinate on the unit sphere in 127 dimensions and $U^2$ has law $\mathrm{Beta}(30,33.5)$. These two variables need not be independent. Use their marginal laws before imposing any restrictions on the readings.

For $p\ge p_0\ge.54$, $X\le-q\le0$, $U\le.83$ and the good sites above, the angle between $v$ and $v_0$ has sine at most $.08/\sqrt p$ and cosine at least $.994$. Its orthogonal error direction belongs to $S\cap Z^\perp$. Consequently
$$
 u^\top v\ \ge\
 .994(.8\sqrt p+.6q\sqrt{1-p})-.6(.83)(.08)/\sqrt{p_0}.
$$
The minimum on $[p_0,1]$ occurs at an endpoint by concavity. The [checker](simplex_check.py) supplies six pairs $(p_0,q)$ giving more than .60.

Take a nested Haar 60-plane inside $S$, with squared projection $p'$ of $Z$ distributed as $\mathrm{Beta}(30,34)$ and $p'\le p$. For each disjoint interval of $p'$ starting at a listed $p_0$, multiply its mass by
$$
 \Pr(X\le-q)-\Pr(\mathrm{Beta}(30,33)>.83^2).
$$
The shorter ambient dimension increases the nuisance tail. The sum exceeds .00668. Subtract $248\Pr(X>.38)$ for any bad site. Each $z_i$ is a spherical coordinate in 128 dimensions and $t_i$ is conditionally a coordinate in 127. The result exceeds .00548. For the scored cone, $p'\ge.56$ and good sites give cosine at least $\sqrt{.56-(.16/.72)^2}>.71$. Subtract only $124\Pr(X>.38)$, leaving more than .071.

On either family the ray saves more than $.01726D$ on success and never increases the objective. The exact shell bound in the log gives more than $.0000946D$ in expectation. For lower gaps, $1-1/T^2>.00019$ already. The fixed-design comparison uses the scored cone at exactly $D$, with alternatives needed only for safety. The algorithm's first batch has a serious limitation. A different admissible objective can hide its axis entirely from unit-radius sites. No inference about the entire near-ceiling window follows from testing these two families.
