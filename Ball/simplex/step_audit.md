# Independent check of the simplex step

Taking [the interpolation result](README.md) as given, I find the conditional minimax proof in [step.md](step.md) valid. Its payoff is change from the true start on one fixed record. It does not provide a worst expected gap lower bound against random probes. The dual signs in [step.py](step.py) agree with differentiating the negative minimum of the fitted quadratic. A dual iterate supplies a radius-constrained lower bound only when its own minimizer is legal.

**The radius qualification matters.** Take $A=I_2$, $y=(3203/1020,-67/68)$ and $\delta=0$. The quadratic with Hessian $\frac12\left(\begin{smallmatrix}5&-3\\-3&5\end{smallmatrix}\right)$ and minimizer $(-35/102,117/170)$ fits after setting $f(0)=0$. Its minimizer has squared norm $76913/130050<1$. Yet $\Phi$ is minimized at $x=(-1/15,1)$, of squared norm $226/225$. Indeed $Z$ has one positive eigenvector $v=(5,-3)$ up to scale. The maximizing Hessian $H=I+3vv^\top/34$ satisfies $y=\operatorname{diag}(H)/2-Hx$, so the active quadratic is minimized there. This embeds in four dimensions with two calls.

**Regression case for the original global tolerance.** Set $A=[e_1,b,10^{-6}e_3]$, $b=(-.8,.6,0)$, $y=(.5,2,.5\cdot10^{-12})$, $\delta=0$. These are exact readings of $f(x)=\|x\|^2/2+1.5[b^\top x]_+^2$ minimized at zero. The old check allowed a positive barycentric Gram entry $20/9$ because its tolerance was $100$. With defaults the reported upper bound was $-.02163104$ and the actual change was $+.01019475$. The geometry violates the theorem's hypothesis. It should be rejected or charged a correction.

**Correction for any independent frame.** Write $a_0=0$, let $L$ be the full barycentric Gram matrix and set
$$
 M=\sum_{i<j}(L_{ij})_+(a_i-a_j)(a_i-a_j)^\top,\qquad
 T=(I+M)^{-1/2},\qquad D=\operatorname{tr}M.
$$
The barycentric gradients $h_i$ obey $h_i^\top(a_j-a_k)=\delta_{ij}-\delta_{ik}$. Thus the Gram matrix after applying $T$ to the sites is $L+\sum_{i<j}(L_{ij})_+(e_i-e_j)(e_i-e_j)^\top$ with nonpositive off-diagonals. Apply interpolation on $TA$ at $Tx$ to $z\mapsto f(T^{-1}z)-5\|T^{-1}z\|^2/4$. Its gradient Lipschitz constant is at most $1.5(1+\|M\|_{\rm op})$. Barycentric coordinates are unchanged and $\|TZT\|_*\le\|Z\|_*$. Hence the bound $\Phi(x)+.75D\|Z\|_*$ is safe in exact arithmetic. The correction vanishes on nonobtuse simplices. Floating point evaluation still needs separate error control.
