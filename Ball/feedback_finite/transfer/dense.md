# Ambient replay and cap audit

[Script](dense.py) · [Log](dense.log) · [Frozen protocol](protocol.md)

The first 12 common tapes at 128 dimensions cover all four families, both radii, all laws and all applicable methods. Fix the active coordinates first, then complete each saved orientation to an ambient orthogonal frame. Compute values from the original hidden function and the residual quadratic. Fit the pilot by least squares and supply ambient columns to the same simplex solver. Compare sites in active coordinates and squared norm, paid indices, reports, acceptance decisions, returned vectors and archived gaps. The adverse law has true origin value $\delta$, initial error $-\delta$ and zero report.

All 2,976 runs used 64 paid readings. The largest site norm was .7282, maximum output discrepancy $4.37\cdot10^{-10}$ and maximum clean gap discrepancy $1.29\cdot10^{-10}$ after rounding up. Guard accepted 143 of 288 proposals and recovered 49 additional decreases. No protected output regressed.

Two qualifications apply.

- The last three fields in cells.csv describe the tilted Guard on every row. The orthogonal pilot's mean coefficient differs in all eight noisy near cells. Its corrected means are in the log. Both protected methods stayed at the initial gap throughout those cells.
- Outside the archive, the aligned frame on $2\|x-e_1\|^2-2$ with exact readings triggered anchor rejection. Guard returned a fallback of norm .999999625, legal in the model but above .99. Future implementations should cap the fallback too. Convexity preserves descent.

**No archived cap violation.** For $d\ne128$ all nonzero recoveries used tilted pilots with zero dual iterations. The inexpensive candidate has norm at most $\|Y\|$ since its margin is at most $4\langle Y,Aw\rangle$. The initial dual point is $1.6Y$. The archived coefficient gives a maximum bound of .89648. At 128, write $P$ for the first 32 rows of the active embedding. A pilot move of norm $r$ has change at least
$$
\tfrac12[\beta-(\beta-1)\|P\|_{op}^2]r^2-r\|P\nabla\phi(0)\|.
$$
Minimize over $[.99,1]$ and compare with archived changes. Together the bounds exclude 14,019 of 14,275 nonzero tilted recoveries. Replaying the remaining 256 reproduces their scores with maximum norm .34048. For all 2,048 orthogonal near cases, strong convexity and the archived gap bound the norm by .05853.
