# Code & Mathematical Proof Audit — `safe-zeroth-order`

**Audit Date:** 2026-12-13  
**Target Journals Assessed:** SIOPT (Primary), SISC/JCP (Not Suitable)  
**Overall Verdict:** **Not Ready for SIOPT, SISC, or JCP (Core Full-Class Separation Unresolved & Proof Strategy Refuted)**

## 1. Automated Integrity & Verification Checks
- `shasum -a 256 -c RESEARCH.sha256`: **PASS**
- Python syntax (`py_compile`, 163 files): **PASS**
- `Ball/stall/ray_pilot/` pure-Python suite (`pre.sha256`, `result.sha256`, `raw.sha256`, `critic_certificate.py`, `family_check.py`, `ray_check.py`, `double_cone_check.py`, `comparison.py`): **ALL PASS** — confirming the counterexample upper bound `< 0.000380` against the required `0.00043` threshold.

## 2. Mathematical Proof Audit (`Ball/stall/ray_pilot/README.md`)
- **Critical Finding:** The repository itself honestly documents that its main proposed proof mechanism (uniform alignment cosine $\ge 0.60$ with probability $\ge 0.00043$) is **false**—refuted by an explicit nonlinear counterexample (`< 0.000380`) and a circular-cone family lower bound (`< 0.000427`).
- **Remaining Results Are Too Narrow for SIOPT/SISC:**
  1. At $d=1536$, the separation between 4-batch (`< 1.029864`) and fixed-batch (`> 1.02991`) is tiny ($< 5 \times 10^{-5}$) and requires near-noiseless evaluations ($c \le 10^{-9}$).
  2. At $d=128$, $c=0.02$, the `2.8978%` vs `0.391%` separation holds only on quadratics, leaving the full strongly-convex smooth class open.
  3. Early stopping beat the calibrated policy in only 7 of 36 transfer comparisons.

## 3. Code Audit
- 163 Python files and 160 Markdown files with heavy historical sprawl (`Ball/`), no root `requirements.txt`, and no unified `verify.py` entry point.

## 4. Actionable Recommendations
1. Pause manuscript drafting until a direct objective-decrease proof closes the full-class moderate-noise separation without the failed cosine-alignment detour.
2. Prune dead exploration branches and add a single root verification script + `requirements.txt`.
