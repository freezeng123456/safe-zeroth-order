# Working brief

**Question.** Can 62 probes plus the [certified ray](stall/ray.md) beat every protected fixed batch at 128 dimensions?

**Game.** Fix a 1-strongly convex, 4-smooth objective before private draws. Its minimizer, queries and output stay in the unit ball. Supply zero at zero. Errors up to $.02/\sqrt{128}$ may react to current and past sites. Require nonincrease on every run. Score worst expected gap through $D=.02592$.

**Decision.** Reject the frozen paired pilot. Required success is cosine .60 with the specified mixture with probability .00043 near $D$. An [independent counterexample](stall/ray_pilot/critic.md) gives below .000380. A [single nonlinear construction](stall/ray_pilot/raw.md) bounds even adaptive orthogonal pilots on 31 lines using both readings by .000407. The [extension](stall/ray_pilot/blocks.md) covers fixed rank through 31 and precommitted orthogonal blocks at .000427. [Exact checks](stall/ray_pilot/raw.sha256). This rules out a sufficient condition only. The [per-run comparison](stall/ray_pilot/comparison.log) includes all smaller gaps.

**Obstacle.** A bounded perturbation can make all readings point elsewhere. The [stopping trial](stall/stop/README.md) retained its missed Wide prediction and losses to Cal. The [1,536-dimensional result](feedback_finite/four.md) uses much lower noise.

**Next test.** Try a rank-61 simplex on the same hard family and the fixed-design obstruction. Check independently whether exterior values can hide the true axis completely.
