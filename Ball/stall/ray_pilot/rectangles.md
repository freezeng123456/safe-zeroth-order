# Joint cost of a bad axis and a large projection

For a Haar orthonormal pair $(u,w)$ in $\mathbb R^{128}$, let
$$
 P=\sum_{i=1}^{32}u_i^2,\quad a=u_1,\quad b=w_1,\quad
 z=(4a+3b)/5,\quad t=\frac{-3a+4b}{5\sqrt{1-z^2}}.
$$
Ignore the null set $|z|=1$. Call the row good if $(|z|,|t|)$ lies in at least one closed rectangle with lower corner $(0,0)$ and upper corner
$$
 (.12,.376),\quad (.19,.366),\quad (.25,.35),\quad (.34,.325),\quad (.42,.30).
$$
Then
$$
 31\Pr(\text{bad row},\ P\ge .36)\le .000076999763<.000100 .
$$
By exchangeability and a union bound this also bounds the chance of $P\ge .36$ with at least one bad row among the first 31. It requires no independence across rows. The [adaptive exposure argument](family.md#why-adaptive-axes-and-arbitrary-output-are-covered) applies whenever each query axis is orthogonal to the preceding axes, and the reports depend only on exposed coordinates, the radius and the history. A proposal outside their span costs one more row in $P$, without any bad-row charge.

## Conditional probability

The row $(a,b)$ has the law of two coordinates of a uniform sphere point. Its angle is uniform, and its squared radius has law $\operatorname{Beta}(1,63)$ by normalizing independent Gaussian coordinates. Rotation followed by the change of variables from the second coordinate to $t$ gives density
$$
 \frac{63}{\pi}(1-z^2)^{62+1/2}(1-t^2)^{62},\qquad |z|,|t|<1.
$$
Given $(a,b)$ the last 127 coordinates of $u$ are rotationally invariant with length $\sqrt{1-a^2}$. Hence $P=a^2+(1-a^2)B$ in conditional law, where $B\sim\operatorname{Beta}(31/2,48)$. The probability that $P\ge .36$ increases with $|a|$ and equals the survival function of $B$ at
$$
 x=\max\{0,(.36-a^2)/(1-a^2)\}.
$$
This calculation retains the dependence of the two events.

## Integer upper sum

Run `python3 rectangle_check.py` here, using only the standard library. [Source](rectangle_check.py) · [Rounded-up bounds by strip](rectangle_check.log).

Set $N=1000$ and $S=10^{30}$. On a cell indexed by $i,j$ with $N|z|\in[i,i+1]$ and $N|t|\in[j,j+1]$, the density factors attain their maxima at the lower endpoints. Every rectangle edge is on this grid. The six strips of the sum cover the full complement up to boundaries. The code uses $63/\pi<21$ and rounds each density factor up to units of $1/S$. Let $L,H$ bound $\sqrt{1-z^2}$ from below and above on the cell by using the right and left endpoints, respectively, and directed integer square roots.

Since $5a=4z-3t\sqrt{1-z^2}$, the following quantities bound $5N|a|$ from above for opposite and equal signs of $z,t$, respectively,
$$
 4(i+1)+3(j+1)H,\qquad
 \max\{4(i+1)-3jL,\ 3(j+1)H-4i\}.
$$
For each, divide by five and round up to an integer $k$. If $k\ge600$, use probability one. Otherwise use the survival function at $x=(600^2-k^2)/(N^2-k^2)$. For $h=31/2$ the CDF is
$$
 F(x)=x^h\sum_{j=0}^{47}\frac{(h)_j}{j!}(1-x)^j,
$$
where $(h)_j$ is the rising factorial. Differentiating gives the beta density and $F(0)=0$. Every summand is nonnegative, so rounding $\sqrt{x}$ down to units of $1/S$ gives a lower bound on $F$. The code evaluates the remaining polynomial exactly by clearing denominators. Rounding the resulting CDF down once more and subtracting from one gives an upper bound for the survival probability.

The two sign cases each have multiplicity two. The sum includes cell area $N^{-2}$, density constant bound $21$, the two rounded density factors, the conditional survival bound and the factor 31. The comparison with $.000100$ is by integer cross multiplication. Combining this charge with the [ideal success bound](family_check.py) below $.000330$ gives a total below $.000407$ whenever the actual and ideal transcripts agree on good axes.
