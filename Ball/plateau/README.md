# One feedback bit can change the limiting risk

**Question.** Does a second opportunity for feedback buy anything measurable when the first opportunity already permits an entire batch of any size?

For an explicit family of 1-strongly convex, 4-smooth objectives, the gain stays strictly positive as dimension grows. The previous [one-axis example](../ridge/rounds.md) separated exact attainment with an exponentially small obstruction. Here one hidden axis tells the solver where a different hidden axis is visible.

## Game and guarantee

Use the [family and constants](lower.md) specified there. Nature fixes a pair of orthogonal unit directions, one of two profiles and an admissible causal error policy before private draws. The policy may depend on the objective and use the current query and past history. The initial reading and true value at zero both equal zero. Pay $k=\lfloor d/2\rfloor$ further readings with errors at most $c/\sqrt d$. Queries and the output lie in the unit ball. A batch must fix all its queries before receiving any of their values. Score worst expected clean suboptimality. A bit restriction concerns how the second result determines the third sites. All the data may be used at output.

Write $R=.36^2-.33^2/7,\ b=.006$. Report unscaled risks as $2.5(R-b^2 C/2)$ so larger $C$ is better.

| Even $d\ge20{,}000$ | Exact | $0\le c\le10^{-5}$ |
|---|---:|---:|
| [Any private two-batch strategy](lower.md), lower bound on risk | $C=.215$ | $C=.215$ |
| [Three batches with one bit](upper.md), upper bound on risk | $C=.250$ | $C=.230$ |
| Guaranteed reduction in original objective gap | $1.575\cdot10^{-6}$ | $6.75\cdot10^{-7}$ |

The comparison is uniform in dimension in the displayed range. It is a small absolute advantage and a subclass result. It does not determine the minimax risk over all smooth strongly convex objectives.

## Mechanism

1. Before any feedback, the queries almost always see only the common linear part of the first profile. A batch designed from those values can point in the estimated first direction. It must divide its queries between two disjoint intervals to learn the second direction. Even granting the exact first projection and the second projection on all informative sites leaves this rank restriction.
2. A single intermediate value identifies the interval. Use the entire final batch there. A regular simplex encodes fresh directional components in the deviations from its mean. A common fresh displacement preserves a further coordinate in the mean. The unknown center value affects that coordinate alone.
3. At moderate dimension, random projected lengths often miss the short interval and the second coordinate can saturate. The [finite obstruction](small.md) rules out the exact-column target even with both coordinates of each query revealed and unlimited rounds at $d=128,256,384,512$. This concerns an absolute target. Comparing feedback to the best two batches at these dimensions is a separate question.

[Lower certificate](lower.py) · [Upper certificate](upper.py) · [Small-dimension certificate](small.py)
