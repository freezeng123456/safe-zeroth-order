# Decision on the 62-call pilot

**Reject the proposed uniform angle guarantee for the frozen pilot.** An independent counterexample gives probability below .000380. Keeping both readings and choosing axes adaptively still gives below .000407 for some fixed objective on up to 31 orthogonal lines. Every fixed design of rank at most 31, even using 62 distinct nonorthogonal lines, falls below .000427 on some instance. The target was .00043 for a .60 cosine. These are obstructions to a sufficient condition. Full-class expected gap at this budget remains unresolved.

[Raw values and arbitrary revisits](raw.md) · [Fixed rank and adaptive blocks](blocks.md) · [Arithmetic checks](raw.sha256).

[Protocol](protocol.md) · [Freeze hash](pre.sha256) · [Independent counterexample](critic.md) · [Family lower bound](family.md) · [Family log](family_check.log) · [Independent log](critic_certificate.log).

## Proof and adversarial review

For $R=\sqrt{\delta\sqrt{127}/1.5}$ and the projected slope definition in the protocol, spherical Poincaré gives mean squared slope error at most $31(1.5R/\sqrt{127}+\delta/R)^2$. The clean odd residual is mean zero and has spherical Lipschitz constant $1.5R$ after subtracting the midpoint quadratic. The noise term uses the deterministic error limit. The chosen radius minimizes this bound. That estimate does not control the required upper tail of alignment. A fresh reviewer given only the model, policy and target constructed [a single admissible nonlinear objective and fixed sign errors](critic.md). The exact arithmetic bound below .000380 rules out a uniform probability proof.

The next step was a lower bound for the pilot class, with no parameter search. A [truncated distance to a circular cone](family.md) permits value errors to replace the true direction by a tilted one at every radius on most axes. The proof treats query adaptation and a proposal outside the measurement span. An independent reviewer checked the construction and adaptive exposure law. The small-angle failure cannot be fixed within this family by changing a common radius, an individual radius or the decoder. The [raw construction](raw.md) extends the result to even parts and repeated axes. The [block proof](blocks.md) also allows nonorthogonal sites nominated within a fresh block before readings in it.

## Comparison and all gaps

For the full 1-strongly convex and 4-smooth class with per-run nonincrease, the [tilted stationary alternatives](../double_cone.md#how-much-can-a-safe-method-save-when-it-does-move) give every private fixed design a fixed objective and field with savings below $.0000073D$. This uses the uniform-axis tail integrated before selecting one fixed orientation. The [certified ray](../ray.md) uses exactly two more values after the 62-value pilot. The scaled sites are unit-ball feasible. With $T=1.0001$, $m=.60$, $\theta=4\lambda B/(A+B+3\lambda B)$ as in that proof, the ray is safe for every proposal. In $\Delta\in[D/T^2,D]$ the cosine event guarantees more than $.01726D$ decrease. Uniform event probability .00043 would give more than $.0000074218D$, sufficient for strict separation. Below that window safety alone leaves a gap at most $D/T^2<(1-.00019)D$. These are the computations for **per-run** protection. The weaker comparator requiring protection only in expectation at stationary starts has a different threshold.

These counterexamples disprove a sufficient hypothesis. They do not imply that the terminal ray always stalls when the cosine is smaller. The next task is to use information absent from the signed measurements or prove savings directly.

Run the following in this directory with Python 3. Only the standard library is needed.

~~~sh
shasum -a 256 -c pre.sha256
python3 critic_certificate.py
python3 family_check.py
python3 ../ray_check.py
python3 ../double_cone_check.py
python3 comparison.py
shasum -a 256 -c result.sha256
shasum -a 256 -c raw.sha256
python3 shell_check.py
python3 core_check.py
python3 rectangle_check.py
python3 blocks_check.py
~~~
