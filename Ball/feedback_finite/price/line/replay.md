# Ambient oracle replay at dimension 128

[Script and run instructions](replay.py) · [Log](replay.log) · [Frozen protocol](protocol.md)

All 19,200 objective, orientation and error-law combinations reproduced the archived arrays exactly from the seed, including the 12 paired COBYQA orientations per shape and radius. We checked the frozen hashes before replay.

For each shape, radius and law, we ran all 12 methods on 15 orientations, using indices 0 through 12, the midpoint and the last. We fixed the objective on the first active ambient axes, completed the saved orientations to orthogonal frames and fed the appropriate columns to the unchanged QR constructors of [Cal](calibrate.py) and [Ray](../../../crossover/methods.py). A separate 60 runs used their ordinary random generators. For the other methods we fit the slope by ambient least squares using the positive square root of the prescribed Gram matrix. Plus reused the safety function. The site audit compared the active coordinates and squared norms retained by the simulator, along with paid indices and all reports. The output check used the full vectors.

All 5,460 runs passed. Maximum absolute discrepancies were below $4.70\times10^{-11}$ for the site statistics, $1.57\times10^{-11}$ for reports, $3.56\times10^{-10}$ in output Euclidean norm and $4.09\times10^{-11}$ for clean gaps. No tested site or output exceeded the unit radius beyond roundoff. Cal, Plus and Ray never increased the clean objective beyond $10^{-12}$ in these runs.

**Budget correction.** Match used 63 readings and Plus used 65. All other internal methods used 64. All 720 COBYQA frame hashes, recorded sites, replies, incumbents and gaps passed independent checks. Thirteen rank-18 exact ramp runs ended early. One boundary run used 60 readings and all 12 near-start runs used 57. The remaining 707 used 64. The [frozen scorer](score_line.py) assumed all COBYQA budgets were spent and counted the unused Match call. The [corrected scorer](score_actual.py) reports actual use separately from allocation.
