# Allowing interior queries

The interpolation in [outer.md](outer.md) also blocks pilots spending some of the 62 calls on arbitrary interior probes. Count the dimension of the span of **all** calls in the open annulus \((r_0,R)\), measured from the origin. Suppose it is at most \(n\) on each run. All other calls may be adaptive. Each row supplies an independent sufficient condition for failure.

| Observations | \(n\) | \(r_0\) | \(R\) | \(h\) | Upper bound on success |
|---|---:|---:|---:|---:|---:|
| exact | 21 | 0 | .647922 | 1 | .00036325 |
| bounded error | 0 | .014 | .318 | .385 | .00042830 |
| bounded error | 1 | .013 | .336 | .416 | .00039210 |
| bounded error | 5 | .011 | .367 | .491 | .00038313 |
| bounded error | 11 | .010 | .398 | .564 | .00039023 |
| bounded error | 15 | .009 | .415 | .603 | .00037820 |
| bounded error | 19 | .009 | .431 | .640 | .00038399 |
| bounded error | 21 | .008 | .445 | .671 | .00042213 |

In particular a successful pilot needs some runs exploring at least 22 independent directions in \((.008,.445)\). The 22 directions need not be orthogonal. There is no claim that 22 suffice.

## Proof

The displayed conjugate interpolant defining \(f_u\) in [outer.md](outer.md) is equivariant under simultaneous rotation of its argument and the hidden unit axis. In particular \(f_u(x)\) depends only on \(r=\|x\|\) and \(x\cdot u\). In a hypothetical transcript with fixed private coins, return exact observations inside the annulus and the shared responses elsewhere. One may reveal all inner products with \(u\) for annulus queries, since they suffice to simulate every exact reading there. Extend any policy to enforce its rank bound on all transcripts by stopping before it would be broken.

After any number of such adaptive linear measurements, \(u\) conditional on the measurements has uniform residual direction in the orthogonal complement of the measured span. This follows by induction from spherical symmetry, since each next unit residual query direction is fixed by the prior observations. Gram–Schmidt gives at most \(n\) orthonormal measurements. For any fixed hypothetical call index append the unit residual of that call and pad with arbitrary adaptive orthogonal measurements to a total of \(n+1\). The squared projection of \(u\) onto this extended span has the same distribution as in a deterministic \((n+1)\)-space by the same induction. It dominates the squared alignment of that call with \(u\). This holds separately for the decoder's final direction too.

For odd \(n\), define
\[
 P_n(s)=\Pr\{\mathrm{Beta}((n+1)/2,(127-n)/2)\ge s^2\}
       =\sum_{j=0}^{(n-1)/2}{63\choose j}(s^2)^j(1-s^2)^{63-j}.
\]
The beta law is the ratio of sums of squared independent normals from a normalized Gaussian direction. The displayed finite sum follows by differentiation. Escaping the common band on any shared call has probability at most \(62P_n(h)\), and recovery on the hypothetical path has probability at most \(P_n(.60)\). The union bound proves the table after averaging over the coins as in [outer.md](outer.md). For exact exterior data the escape term vanishes. The zero-rank case uses the sharper one-dimensional cap bound in that note.

## Constants

For the exact and zero-rank rows use the corresponding witnesses of [outer.md](outer.md). For the other rows use the same two-ball construction there with \(k=2.2\) and
\[
 T=\tfrac13\left[h(b+4a)+\sqrt{2(b^2+6D+4a^2+8h^2ab)}\right],
 \quad t=\frac{3T+h(b-4a)}{2T},\quad A=\sqrt{L^2+T^2-2LhT}.
\]
Use the outer shared reading above \(R\) and the exact reading in the annulus. For \(r\le r_0\), return \(5r^2/4\) on the band. The origin tangent and the curvature bounds give error at most \(bhr_0+3r_0^2/4\). Off the band return exact readings. Run `python3 mixed.py` for the inequalities and tail bounds.
