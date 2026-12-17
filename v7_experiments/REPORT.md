# SafeRayPEP-v7.1: Verification, Optimization & Literature Positioning Report

## 1. Problem Specification & Scope Boundaries

- **Function class**: $f \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$ (benchmark default $\mu = 1, L = 4$), with unconstrained minimizer $x^* \in B_2^d(0,1)$ and initial point $x_0 = 0$.
- **Noise model**: Solver-agnostic bounded adaptive adversarial zeroth-order noise $|\xi_k| \le \varepsilon = c/\sqrt{d}$ (`O1_anti_descent`, `O2_unsafe_return_trap`, `O3_pep_curvature`, `O4_iid_rademacher`).
- **Hard constraints**:
  - **(C1) Domain safety**: $\|x_k\|_2 \le 1$ and $\|x_{\text{out}}\|_2 \le 1$.
  - **(C2) Sub-dimensional finite query budget**: $q \le Q = 1 + \lfloor d/2 \rfloor < d$.
  - **(C3) Deterministic every-run monotonicity**: $f(x_{\text{out}}) \le f(x_0)$ with probability 1 (including $x_0 = x^*$).
  - **(C4) Hard per-query sublevel safety (Tier-2)**: $f(x_k) \le f_{\text{thresh}} = f(x_0) + \Delta_0$ for every query $k = 1, \dots, Q$, given valid priors $G_0 \ge \|\nabla f(x_0)\|_2$ and $\Delta_0 > 0$.
- **Explicit Scope Boundaries**:
  1. C4 is a self-referential objective sublevel-set safety constraint (bounded-excursion safe descent), not decoupled unknown black-box constraints $g_i(x) \le 0$.
  2. The online certifier uses a sufficient 1D collinear $(\mu, L)$-interpolation / PEP relaxation rather than a multi-dimensional Gram-matrix SDP-PEP.
  3. Deterministic w.p.-1 guarantees hold strictly for $f \in \mathcal{F}_{\mu, L}$ (or when $\mu_{\text{eff}} = -L$ from query 0); online nonconvexity escalation is a best-effort misspecification safeguard.
  4. In the sub-dimensional regime $Q < d$, $G_0 \ge \|\nabla f(x_0)\|_2$ is an information-theoretically necessary prior to certify the first query $x_1 \neq x_0$.

## 2. Literature Positioning Matrix (Adjacent Streams)

| Stream / Representative Work | Safety & Noise Model | Budget Scale | Key Separation |
| :--- | :--- | :--- | :--- |
| **SafeOpt** (Sui et al., ICML 2015) | Stochastic sub-Gaussian; GP/RKHS high-probability safety | $T \gg d$; $O(T^3)$ | Probabilistic, non-adversarial, intractable acquisition at high $d$ |
| **LB-SGD / s0-LBM** (Usmanova et al., JMLR 2024) | Stochastic 1/2-point ZO; high-probability feasibility | Asymptotic $T \gg d$ | Boundary log-barrier slowdown; no deterministic every-run monotonicity |
| **Safe OCO** (Chaudhary & Kalathil, AAAI 2022; Chang et al., 2024) | Unknown linear constraints; high-probability anytime safety | Pure exploration $T_0 = O(T^{2/3}) \gg d$ | Linear constraints, probabilistic, super-dimensional |
| **SZO-QQ / SZO-LP** (Guo et al., arXiv:2303.16659v4, 2023–2024) | Local quadratic safe balls from smoothness constants + QCQP/LP | $\Omega(d)$ per iteration ($Q \gg d$) | Handles decoupled constraints, but cannot execute at $Q < d$; probabilistic under noise |
| **Deterministic/Adversarial Noise ZO** (Singer & Vondrák 2015; Risteski & Li 2016; Pasechnyuk-Vilensky et al., arXiv:2306.16371v5, 2026) | Uniformly bounded deterministic/adversarial noise; finite-budget MALN bounds on $B_R$ | Minimax lower/upper bounds | No per-query safety (C4) and no w.p.-1 monotonicity (C3) |
| **Subspace DFO & PEP** (Berahas et al. 2022; Kozak et al. 2023; Cartis & Roberts 2023; Taylor et al. 2017) | Orthogonal random subspaces; offline $(\mu, L)$-PEP worst-case analysis | Unconstrained | No online PEP safe-horizon certification under adversarial noise |

## 3. SafeRayPEP-v7.1 Upgrades & 599-Run Verification

`SafeRayPEP-v7.1` (`v7_experiments/algo_v7.py`) adds two zero-leakage, independently audited upgrades on top of `v7.0`:
1. **Compressed-Step Symmetric Collinear Continuation (`F2g_80_m1`)**: when a ray step is compressed (`t_star < 0.80 * r_ray`, `max_mid_steps=1`, `end_rem=12`), reuses unclamped collinear history along `v` with analytical ray-ball bounds.
2. **Global $L$-Smoothness Chord Gradient Bound (`Opt1_ChordG`)**: replaces cumulative path-length inflation `g_bound + L * step` with `min(g_bound + L * step, G0 + (1 + 1e-12) * L * ||x_curr - x0||_2)`, unconditionally valid for all $L$-smooth convex and nonconvex functions with zero hyperparameters and zero extra queries.

Reproduce the full 599-run (32-cell) verification with:

```bash
python3 v7_experiments/verify_v71_599runs.py
```

### Summary of Verified Results (1-Thread BLAS, 0/599 Violations Across All Solvers)

| Suite | `v7.0_auto` | `F2g_80_m1` | `v7.1_auto` (`F2g + ChordG`) | Gain vs `v7.0` | Violations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `L1–L8` Legal-Class Core (115 runs) | 23.99% | 24.62% | **24.62%** | +0.62pp | **0 / 115** |
| `U1–U8` Unseen Suite (144 runs) | 18.59% | 19.80% | **19.88%** | +1.29pp | **0 / 144** |
| `NB_A1..C2` New-Budget Holdout (340 runs) | 17.53% | 18.48% | **18.75%** | +1.22pp | **0 / 340** |

- **Resolved Audit #30 Blocker (`NB_B5`, $d=208, Q=105$, `bdgap`, `O2`)**: `v7.0_auto = 32.32%`, `F2g_80_m1 = 31.88% (-0.44pp)`, `v7.1_auto = 32.79% (+0.47pp above v7.0)`.
- **Rejected Ablations (Not Merged)**: `Opt2_ShiftPEP` (+20–30% CPU overhead, +0.00pp on NB holdout, -0.20pp on `L6_O3`) and `Opt3_Asym1Q` (severe tail regressions `-2.01pp` on `U7` and `-1.75pp` on `NB_A6`).
