# Why a fixed low-rank pilot cannot escape by mixing axes

The [raw-value obstruction](raw.md) also defeats **every fixed 62-site pilot of rank at most 31**, even with nonorthogonal sites, private randomness, arbitrary decoding and output outside its measurement span. In fact the following class of adaptive blocks works.

Before the first reading of each block, choose a subspace orthogonal to the previous blocks and nominate lines in it, as functions of earlier data and the private tape. Within the block take any readings along its nominated lines. Use fixed upper budgets for the ranks and numbers of lines in the blocks summing to at most 31 and 62, respectively. Empty slots can be padded. The rank is the dimension of the block subspace. There is no restriction to one reading per line.

Under the same assumptions and at gap $D=.02592$, for any such policy some fixed smooth objective and fixed admissible field give
$$
 \Pr(\text{cosine}\ge .60)<.000427<.00043 .
$$
[Exact check](blocks_check.py) · [Output](blocks_check.log). This permits arbitrary line directions within each precommitted block. It leaves open adaptive choice of new combinations within an already observed subspace.

## Bad lines

Use precisely the objective, actual and ideal fields, and averaging distribution of [the raw-value proof](raw.md). As each block is chosen, expose both hidden coordinates on a full orthonormal basis of its subspace. All its possible observations are now determined. Preserve the full span, pad to rank 31 and include the proposal residual as the 32nd axis. On success the squared projection of $u$ onto this enlarged space is at least .36.

For the probability of one particular nominated line being bad together with this projection event, start the block's exposure basis with that line. Earlier choices and the set of nominated lines within this block are unchanged. Completing the basis reveals exactly the same subspace information. All later choices of the simulated policy and the projection event are therefore unchanged. Conditional rotational invariance on the unused space gives the [same joint Haar calculation](rectangles.md) for this nominated position. Pad rank slots with unused coordinates for the analysis if necessary, deferring any such padding until after the policy has chosen its true subspaces. Equivalently, conditional on the random position at the start of a new block one may reserve a predetermined collection of coordinate labels for this block and expose the needed labels first, using any residual labels for padding at the end. This is valid because unused Haar coordinates are exchangeable conditional on all exposed coordinates. Do not expose padding directions before later physical subspaces are chosen.

The per-line estimates can be summed with no independence assumption. The rectangle bound charged 31 axes using $21$ for the density constant. Replacing it by $63/3.14159$ and allowing 62 lines gives a total less than .000147059.

## The unused sign

For the ideal experiment the full transcript depends only on $Z=.8u+.6w$ and the tape. Pad the exposed span to exactly 31 dimensions **before** adjoining the residual of the proposal $v$. Choose the 32nd axis so that the coefficient of $v$ on it is nonnegative. All such choices can be made using the tape and the first 31 coordinates. Let $P_j$ be the squared projection of $Z$ onto the first $j$ axes. For a nonpositive 32nd coordinate of $Z$,
$$
 Z^\top v\le \sqrt{P_{31}}.
$$
For a positive coordinate use $\sqrt{P_{32}}$. The sign is a fair coin independent of both squared norms. The success probability conditional on $Z$ and the tape is an increasing function of $Z^\top v$ by the [ideal tail formula](family.md#why-adaptive-axes-and-arbitrary-output-are-covered). The new upper bound is therefore $(I_{31}+I_{32})/2$, where
$$
 I_j=\mathbb E\Pr\left(X\ge
 \frac{.75-\sqrt P}{.75\sqrt{1-P}}\ \middle|\ P\right),\quad
 P\sim\operatorname{Beta}(j/2,(128-j)/2),
$$
and $X$ is an independent coordinate on the unit sphere in 127 dimensions.

The checker uses 8,192 cells with the conditional tail rounded up at each right endpoint. For $I_{32}$ it uses exact beta masses. For $I_{31}$ it rounds the unimodal density up at its larger endpoint unless the mode is interior to the cell, in which case the two powers are bounded separately. The combined ideal term is below .000279206. Together with the bad-line bound this gives less than .000427, averaged over frames and tapes, and therefore for one fixed frame over tapes alone.
