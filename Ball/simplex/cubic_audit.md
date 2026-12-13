# Independent audit of the fixed gap

**Verdict.** The reduction in [cubic.md](cubic.md) works for both classes. It concerns the complexity of estimating gradient error with a supplied simplex and variable dimension. It gives no query lower bound for choosing a step or adapting probes.

**Premise.** [Chuzhoy and Khanna, §5, Theorem 5.1](https://www.cis.upenn.edu/~sanjeev/papers/journal_dir_multicut.pdf#page=24) explicitly give the promise with fractions $\gamma$ and $(1-\epsilon_0)\gamma$ and degrees 1 through 3. Taking rational $\beta,\alpha$ strictly between those fractions in increasing order preserves all promised instances. [Alimonti and Kann](https://doi.org/10.1016/S0304-3975(98)00158-3) confirm cubic Max Cut APX-completeness. The precise promise here relies on the former statement.

**Geometry and encoding.** The binomial tail is bounded by $\sum_{\ell>k}2^{-\ell}=2^{-k}$. Multiplication by the sum of the two row norms costs at most 4, leaving every off-diagonal of $H^2$ at most $-\epsilon^2/(2n)$ and row sums positive. A common denominator for $H$ is $2^k k!D^k$ for common denominator $D$ of $C$. Its bit length is $O(\log^2 n)$ for fixed constants. Determinants of the cleared matrix and minors have polynomial bit length.

**Numerics of the proof.** At $\epsilon\le10^{-3}$, the series and inverse remainder coefficients are at most $49.346$ and $66.565$. Writing $F=E-I$, each corner perturbation is bounded by $2|F_{ii}|+\sum_j F_{ij}^2\le165\epsilon^2$. The squared norm coefficient is at most $1.004^2\cdot165(2+0.000165)<333$. The Gram error adds at most 2, so the squared gradient error coefficient is below $335/4<90$. Taylor's box bounds the full class from above, while diagonal sign Hessians witness the lower bound even for quadratics.

Finally $\mathcal R^2/n\le1/4+1.5\epsilon+90\epsilon^2\le0.25159$. After squaring the estimate, combined error is below $0.24\epsilon\Delta n$ against a midpoint margin of at least $0.5\epsilon\Delta n$. The deterministic no-PTAS conclusion follows.
