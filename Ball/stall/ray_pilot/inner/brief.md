# Working brief

At dimension 128 and 64 calls, does a radius-.16 simplex followed by the certified ray need a uniform .60 cosine tail to beat protected fixed designs?

Keep full-class per-run safety, a clean objective fixed before the private tape, and arbitrary errors bounded by .02/√128 after each query. The score ceiling is .02592.

**Decision.** For the anisotropic inner cone and the scored cone, direct analysis certifies savings above .000051 of the ceiling. The fixed-design bound is .0000073 under per-run protection and .000044 under stationary protection in expectation. Lower gaps outside the specified window are covered by safety. The same anisotropic example gave zero .60 hits in 40,000 frozen numerical draws at any common radius. That tail result is statistical. The expected-gain proof is deterministic apart from analytically integrating Haar randomness.

The proof needs both a conditional squared residual bound on the 62 readings and a bound on the true contrast at the two ray sites. It covers neither arbitrary nonlinear scores near the ceiling nor arbitrary decoders.

Next test whether the angular mean-square residual and the contrast penalty can simultaneously be large on one admissible function, conditioning on the squared projection of the hidden axis. The conditional certificate in [gain.md](gain.md) gives explicit inequalities to check.

[Proof and checks](gain.md) · [Frozen statistical check](README.md)
