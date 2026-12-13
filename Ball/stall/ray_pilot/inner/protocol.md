# Inner simplex obstruction, frozen validation

All files in this directory concern one proposal and one teacher. This is a statistical test of a necessary claim for a proposed sufficient condition, separate from all theorem statements.

Use d = 128, D = .02592, sigma = .02/sqrt(d), s = sqrt(2 D), b = .25 and a = sqrt(1-b²). In coordinates (t,z,w) of dimensions (1,111,16), let
`f(x) = ||x||²/2 − s t + 1.5 dist²((t,z), C)`, with `C = {a||z|| + b(t−s) ≤ 0}`.
For each query ru, h = a||u_z||+b u_t. Add the query-local error
`sigma sign((.04−.16 s)u_t + 1.5(.16 h − b s)_+² − mu)`, where `mu = 1.5(a .16 sqrt(111/128) − b s)²`.
Use exact y(0) = 0. The pilot is a Haar regular simplex of 62 unit vertices u, all at the same radius, with normalized proposal −sum(y_i u_i).

Test 40,000 independent draws using NumPy default_rng(271828), a 128 by 17 Gaussian QR with positive R diagonal, and centering the first 62 rows. The primary event is that some common radius r in (0,1] yields cosine ≥ .60. Recursively bound the cosine inequality over continuous intervals. Count every unresolved draw as a potential success. Use the one-sided exact binomial tail at probability .00043 to test the claim and report upper confidence limits. The check is numerical, without directed rounding. The random seed, objective, noise, proposal, dimensions, radii and sample size were frozen before fresh validation.

A secondary descriptive check uses r=.16 only, g=s/1.0001, ray sites −.2 g v and .3125 g v. Use the terminal errors (−sigma,+sigma) and step
`g clip((y_minus−y_plus−2 sigma−g²(2 .2²−.3125²/2))/(2 g²(.2+.3125)),0,.1)`.
Report positive steps, objective decrease, and adverse tails. This describes one instance, without establishing a uniform expected gain.

Exploration used a QR sign convention that need not produce Haar draws, so exploratory frequencies have no inferential role. The validation includes the diagonal sign correction.

