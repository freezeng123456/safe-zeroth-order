"""
Red-Team Counterexample Suite & v3 vs v4.1 Benchmark Runner.

Enforces single-threaded BLAS via environment variables (also recommended at CLI):
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

Runs:
  - Red-Team 1: Worst-case deterministic adversarial noise + nonconvex L=4
    piecewise quadratic stress test (5,200+ trials; hard assert 0 violations).
  - Red-Team 2: Balanced 50/50 kappa=4 vs Rank-1 spike spectrum verifying exact
    Haar rotation formula r^2 ||H_S_traceless||_F^2 / (2(k+2)).
  - Red-Team 3: 3-point 1D (mu, L)-PEP vs Level 1 symmetric 2-point vs legacy
    Level 2 chord threshold and certified step comparison.
  - Head-to-Head Benchmark: d=128, Delta0=0.02592, c=0.02, L=4, T in {64, 128}
    on quad_iso, quad_geom, quad_hard4, nonquad_odd4.

Outputs: results.json
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Callable, Dict, List, Tuple

# Ensure single-threaded BLAS if not already set externally
for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import numpy as np

from improved_algo import (
    WorstCaseAdversarialOracle,
    _eval_pep3_upper_bound,
    blind_safe_radius,
    certify_1d_level1,
    certify_1d_level2_chord_legacy,
    certify_1d_pep3,
    haar_orthogonal_matrix,
    run_safe_subspace_cd_v3,
    run_safe_subspace_cd_v41,
)

# Global problem constants (strictly aligned with v3 specification)
D = 128
C_NOISE = 0.02
EPS = C_NOISE / math.sqrt(D)  # ~0.00176776695
L_GLOBAL = 4.0
MU_CONVEX = 1.0
DELTA0 = 0.02592


# =============================================================================
# Benchmark Problem Constructors (all globally L=4 smooth, f(x) >= 0, f(0) = 0)
# =============================================================================

def make_problem(name: str, seed: int) -> Tuple[Callable[[np.ndarray], float], Callable[[np.ndarray], np.ndarray], np.ndarray, float, bool]:
    """
    Returns (func, grad_func, x0, G0, is_nonconvex).
    All objectives satisfy global L=4 smoothness and f(x) >= f(0) = 0.
    """
    rng = np.random.default_rng(seed)

    if name == "quad_iso":
        # Isotropic quadratic with lambda = 2.0 in [1, 4], ||grad f(x0)|| = 1.0
        lam = np.full(D, 2.0, dtype=np.float64)
        u0 = rng.standard_normal(D)
        u0 /= np.linalg.norm(u0)
        x0 = u0 * 0.5  # ||H x0|| = 1.0
        func = lambda x: 0.5 * float(np.dot(lam * x, x))
        grad = lambda x: lam * x
        G0 = float(np.linalg.norm(grad(x0)))
        return func, grad, x0, G0, False

    if name == "quad_geom":
        # Geometrically spaced eigenvalues from mu=1.0 to L=4.0
        lam = np.geomspace(MU_CONVEX, L_GLOBAL, D)
        u0 = rng.standard_normal(D)
        u0 /= np.linalg.norm(u0)
        raw_g = lam * u0
        x0 = u0 / np.linalg.norm(raw_g)
        func = lambda x: 0.5 * float(np.dot(lam * x, x))
        grad = lambda x: lam * x
        G0 = float(np.linalg.norm(grad(x0)))
        return func, grad, x0, G0, False

    if name == "quad_hard4":
        # Balanced 50/50 kappa=4 spectrum (half lambda=1, half lambda=4)
        lam = np.empty(D, dtype=np.float64)
        lam[: D // 2] = MU_CONVEX
        lam[D // 2 :] = L_GLOBAL
        u0 = rng.standard_normal(D)
        u0[: D // 2] *= 0.85
        u0[D // 2 :] *= 0.15
        raw_g = lam * u0
        x0 = u0 / np.linalg.norm(raw_g)
        func = lambda x: 0.5 * float(np.dot(lam * x, x))
        grad = lambda x: lam * x
        G0 = float(np.linalg.norm(grad(x0)))
        return func, grad, x0, G0, False

    if name == "nonquad_odd4":
        # Smooth non-quadratic, genuinely nonconvex odd-perturbed objective:
        #   f(x) = 0.5 * sum(lam_i * x_i^2) + alpha * sum(x_i^3 / (1 + x_i^2))
        # With lam_i = 1.5, alpha = 1.4:
        #   - f(x) >= 0.05 * ||x||^2 >= 0 globally (f_min = 0 at x = 0)
        #   - sup_x |f''(x_i)| <= 1.5 + 1.4 * 1.41 = 3.474 < 4.0 = L globally
        #   - inf_x f''(x_i) = 1.5 - 1.4 * 1.41 = -0.474 < 0 (genuinely nonconvex!)
        lam = np.full(D, 1.5, dtype=np.float64)
        alpha = 1.4
        u0 = rng.standard_normal(D)
        u0 /= np.linalg.norm(u0)

        def func(x: np.ndarray) -> float:
            x2 = x * x
            return 0.5 * float(np.dot(lam, x2)) + alpha * float(np.sum((x2 * x) / (1.0 + x2)))

        def grad(x: np.ndarray) -> np.ndarray:
            x2 = x * x
            denom = (1.0 + x2) ** 2
            return lam * x + alpha * (3.0 * x2 + x2 * x2) / denom

        x0 = u0 * 0.65
        G0 = float(np.linalg.norm(grad(x0)))
        return func, grad, x0, G0, True

    raise ValueError(f"Unknown problem: {name}")


# =============================================================================
# Red-Team 1: Worst-Case Deterministic Adversarial Noise + Nonconvex L=4 Stress
# =============================================================================

def _make_piecewise_nonconvex_1d(
    slope0: float,
    t_switch: float,
    L: float = 4.0,
    curv_left: float = 4.0,
    curv_right: float = -4.0,
) -> Callable[[float], float]:
    """
    Construct a C^{1,1} 1D piecewise quadratic phi(t) with phi(0) = 0, phi'(0) = slope0,
    exact global Lipschitz gradient constant L (curv_left, curv_right in [-L, L]):
      - For t <= t_switch: phi''(t) = curv_left
      - For t >  t_switch: phi''(t) = curv_right
    Note: curv_left = +L on [-r, 0] and curv_right = -L on [0, r] is the exact
    worst-case nonconvex counterexample that fools L_tilde = 1.5 certificates.
    """
    if t_switch >= 0.0:
        val_sw = slope0 * t_switch + 0.5 * curv_left * (t_switch ** 2)
        grad_sw = slope0 + curv_left * t_switch

        def phi(t: float) -> float:
            if t <= t_switch:
                return slope0 * t + 0.5 * curv_left * (t * t)
            dt = t - t_switch
            return val_sw + grad_sw * dt + 0.5 * curv_right * (dt * dt)
    else:
        val_sw = slope0 * t_switch + 0.5 * curv_right * (t_switch ** 2)
        grad_sw = slope0 + curv_right * t_switch

        def phi(t: float) -> float:
            if t >= t_switch:
                return slope0 * t + 0.5 * curv_right * (t * t)
            dt = t - t_switch
            return val_sw + grad_sw * dt + 0.5 * curv_left * (dt * dt)

    return phi


def run_redteam_1() -> Dict[str, object]:
    """
    Red-Team 1:
      - Negative control: verify that misusing L_tilde=1.5 (strict_nonconvex_guard=False)
        on the worst-case nonconvex L=4 piecewise quadratic (+4 on t<=0, -4 on t>0)
        DOES trigger safety violations.
      - Stress Test A (5,000 trials): 1D worst-case deterministic adversarial noise
        on nonconvex L=4 piecewise quadratics with strict_nonconvex_guard=True.
      - Stress Test B (200 trials): full d=128 nonconvex piecewise quadratic runs
        under WorstCaseAdversarialOracle (mode='adversarial_pep' & 'adversarial_probe').
      - Hard assertion: 0 safety violations across all 5,200 guarded trials!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260401)

    # 1. Negative control: prove why strict_nonconvex_guard is mandatory
    # Exact worst-case nonconvex L=4 counterexample:
    #   phi''(t) = +4 for t <= 0, phi''(t) = -4 for t > 0, with small positive slope0 > 0.
    #   Then (phi(+r) - phi(-r)) / (2r) = slope0 - 2*r < 0, fooling L_tilde=1.5!
    neg_ctrl_violations = 0
    neg_ctrl_trials = 500
    for _ in range(neg_ctrl_trials):
        r = float(rng.uniform(0.06, 0.14))
        slope0 = float(rng.uniform(0.04, 0.12))
        phi = _make_piecewise_nonconvex_1d(slope0=slope0, t_switch=0.0, L=L_GLOBAL, curv_left=+L_GLOBAL, curv_right=-L_GLOBAL)
        f0_t = phi(0.0) + EPS
        fp_t = phi(+r) - EPS
        fm_t = phi(-r) + EPS
        cert_bad = certify_1d_level1(fm_t, f0_t, fp_t, r, EPS, L_GLOBAL, MU_CONVEX, 0.0, strict_nonconvex_guard=False)
        if cert_bad.certified_descent and cert_bad.t_star > 0.0:
            # True phi(t*) > 0 violates the certified descent / zero-slack safety bound!
            if phi(cert_bad.t_star) > 1e-12:
                neg_ctrl_violations += 1

    # 2. Stress Test A: 5,000 1D adversarial nonconvex L=4 piecewise quadratic trials
    n_1d_trials = 5000
    violations_1d = 0
    max_excess_1d = -1e9
    certified_count_1d = 0

    for i in range(n_1d_trials):
        r = float(rng.uniform(0.01, 0.15))
        slope0 = float(rng.uniform(-1.5, 0.5))
        t_sw = 0.0 if (i % 3 == 0) else float(rng.uniform(-r, 1.5 * r))
        c_left = float(rng.choice([-4.0, -2.0, 0.0, 2.0, 4.0]))
        c_right = float(rng.choice([-4.0, -2.0, 0.0, 2.0, 4.0]))
        phi = _make_piecewise_nonconvex_1d(slope0=slope0, t_switch=t_sw, L=L_GLOBAL, curv_left=c_left, curv_right=c_right)

        # Deterministic worst-case adversarial noise cycling across all 8 corners of {-eps, +eps}^3
        corner = i % 8
        xi_m = EPS if (corner & 1) else -EPS
        xi_0 = EPS if (corner & 2) else -EPS
        xi_p = EPS if (corner & 4) else -EPS

        fm_t = phi(-r) + xi_m
        f0_t = phi(0.0) + xi_0
        fp_t = phi(+r) + xi_p

        cert = certify_1d_pep3(
            f_minus=fm_t,
            f_zero=f0_t,
            f_plus=fp_t,
            r=r,
            eps=EPS,
            L=L_GLOBAL,
            mu=MU_CONVEX,
            delta_slack=DELTA0,
            strict_nonconvex_guard=True,
        )
        assert abs(cert.L_tilde_used - L_GLOBAL) < 1e-12, "strict_nonconvex_guard must bind L_tilde = L = 4.0"
        assert abs(cert.mu_eff_used - (-L_GLOBAL)) < 1e-12, "strict_nonconvex_guard must bind mu_eff = -L = -4.0"

        if cert.certified_descent and cert.t_star > 0.0:
            certified_count_1d += 1
            true_diff = phi(cert.t_star) - phi(0.0)
            excess = true_diff - cert.upper_bound_at_t_star
            max_excess_1d = max(max_excess_1d, excess)
            if true_diff > cert.upper_bound_at_t_star + 1e-10 or true_diff > DELTA0 + 1e-12:
                violations_1d += 1

    # 3. Stress Test B: 200 full d=128 nonconvex piecewise quadratic runs (T=64)
    #    under deterministic worst-case adversarial oracle (total queries > 12,000!)
    n_highd_trials = 200
    violations_highd = 0
    total_highd_queries = 0
    for i in range(n_highd_trials):
        u_adv = rng.standard_normal(D)
        u_adv /= np.linalg.norm(u_adv)
        t_sw = 0.0 if (i % 2 == 0) else float(rng.uniform(0.01, 0.08))
        c_l = +L_GLOBAL if (i % 2 == 0) else -L_GLOBAL
        c_r = -L_GLOBAL if (i % 2 == 0) else +L_GLOBAL
        s0 = 0.08 if (i % 2 == 0) else -0.6
        phi_1d = _make_piecewise_nonconvex_1d(slope0=s0, t_switch=t_sw, L=L_GLOBAL, curv_left=c_l, curv_right=c_r)
        x0 = rng.standard_normal(D)
        x0 /= np.linalg.norm(x0)
        x0 *= 0.4

        def f_nc(x: np.ndarray, _u=u_adv, _x0=x0, _phi=phi_1d) -> float:
            dx = x - _x0
            proj = float(np.dot(dx, _u))
            orth = dx - proj * _u
            return _phi(proj) + 0.5 * 2.0 * float(np.dot(orth, orth))

        def g_nc(x: np.ndarray, _u=u_adv, _x0=x0, _tsw=t_sw, _cl=c_l, _cr=c_r, _s0=s0) -> np.ndarray:
            dx = x - _x0
            proj = float(np.dot(dx, _u))
            orth = dx - proj * _u
            if proj <= _tsw:
                dphi = _s0 + _cl * proj
            else:
                dphi = (_s0 + _cl * _tsw) + _cr * (proj - _tsw)
            return dphi * _u + 2.0 * orth

        G0 = float(np.linalg.norm(g_nc(x0)))
        mode_oracle = "adversarial_pep" if (i % 2 == 0) else "adversarial_probe"
        oracle = WorstCaseAdversarialOracle(f_nc, x0, EPS, DELTA0, mode=mode_oracle, grad_func=g_nc)
        res = run_safe_subspace_cd_v41(
            oracle=oracle,
            x0=x0,
            T=64,
            L=L_GLOBAL,
            mu=MU_CONVEX,
            eps=EPS,
            delta0=DELTA0,
            G0=G0,
            f_min=None,  # No lower-bound assumption on nonconvex function!
            mode="adaptive",
            k_compact=26,
            strict_nonconvex_guard=True,
            seed=1000 + i,
        )
        violations_highd += res.violations
        total_highd_queries += res.queries_used

    total_violations = violations_1d + violations_highd
    assert neg_ctrl_violations > 0, "Negative control should demonstrate violations when L_tilde=1.5 is misused on nonconvex L=4"
    assert total_violations == 0, f"HARD ASSERT FAILED: Red-Team 1 had {total_violations} safety violations!"

    return {
        "passed": True,
        "negative_control_Ltilde_1_5_trials": neg_ctrl_trials,
        "negative_control_Ltilde_1_5_violations": neg_ctrl_violations,
        "stress_1d_trials": n_1d_trials,
        "stress_1d_certified_steps": certified_count_1d,
        "stress_1d_violations": violations_1d,
        "stress_1d_max_bound_excess": float(max_excess_1d),
        "stress_highd_trials": n_highd_trials,
        "stress_highd_total_queries": total_highd_queries,
        "stress_highd_violations": violations_highd,
        "total_guarded_trials": n_1d_trials + n_highd_trials,
        "total_guarded_violations": total_violations,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# Red-Team 2: Balanced 50/50 kappa=4 vs Rank-1 Spike (Haar Rotation Formula)
# =============================================================================

def run_redteam_2() -> Dict[str, object]:
    """
    Empirically and analytically verifies the exact Haar random rotation formula:
        E_{Q ~ Haar(O(k))}[ sum_{i=1}^k ((r/2) * q_i^T H_S_traceless q_i)^2 ]
            = r^2 * ||H_S_traceless||_F^2 / (2 * (k + 2))
    comparing:
      1. Balanced 50/50 kappa=4 spectrum (eigenvalues half 4.0, half 1.0):
         ||H_S_traceless||_F^2 = 2.25 * k => E[||b||^2] = 1.125 * r^2 * k/(k+2) = Theta(r^2)
         (DOES NOT VANISH as k grows!).
      2. Rank-1 spike spectrum (one eigenvalue 4.0, k-1 eigenvalues 1.0):
         ||H_S_traceless||_F^2 = 9*(1 - 1/k) => E[||b||^2] = 4.5 * r^2 * (1 - 1/k)/(k+2) = O(r^2/k)
         (genuinely vanishes as k grows).
      3. Antipodal central difference: exact 0.0 quadratic curvature bias on both spectra.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260402)
    r = 0.08
    n_mc = 1500
    k_list = [8, 16, 24, 28, 32, 64]

    balanced_rows = []
    spike_rows = []

    for k in k_list:
        lam_bal = np.empty(k, dtype=np.float64)
        lam_bal[: k // 2] = 4.0
        lam_bal[k // 2 :] = 1.0
        lam_bal_0 = lam_bal - np.mean(lam_bal)
        frob_sq_bal = float(np.sum(lam_bal_0 ** 2))
        theory_bal = (r * r * frob_sq_bal) / (2.0 * (k + 2.0))
        unrotated_bal = 0.25 * (r * r) * frob_sq_bal

        lam_spk = np.ones(k, dtype=np.float64)
        lam_spk[0] = 4.0
        lam_spk_0 = lam_spk - np.mean(lam_spk)
        frob_sq_spk = float(np.sum(lam_spk_0 ** 2))
        theory_spk = (r * r * frob_sq_spk) / (2.0 * (k + 2.0))
        unrotated_spk = 0.25 * (r * r) * frob_sq_spk

        emp_bal = 0.0
        emp_spk = 0.0
        antipodal_bias_max = 0.0

        for _ in range(n_mc):
            Q = haar_orthogonal_matrix(k, rng)
            Q2 = Q * Q
            quad_bal = lam_bal_0 @ Q2
            quad_spk = lam_spk_0 @ Q2
            emp_bal += float(np.sum((0.5 * r * quad_bal) ** 2))
            emp_spk += float(np.sum((0.5 * r * quad_spk) ** 2))

        emp_bal /= n_mc
        emp_spk /= n_mc

        Q_test = haar_orthogonal_matrix(k, rng)
        for lam_vec in (lam_bal, lam_spk):
            f_q = lambda z, _l=lam_vec: 0.5 * float(np.dot(_l * z, z))
            for i in range(k):
                qi = Q_test[:, i]
                est = (f_q(r * qi) - f_q(-r * qi)) / (2.0 * r)
                antipodal_bias_max = max(antipodal_bias_max, abs(est))

        rel_err_bal = abs(emp_bal - theory_bal) / theory_bal
        rel_err_spk = abs(emp_spk - theory_spk) / theory_spk
        assert rel_err_bal < 0.06, f"Balanced Haar formula mismatch at k={k}: rel_err={rel_err_bal}"
        assert rel_err_spk < 0.06, f"Spike Haar formula mismatch at k={k}: rel_err={rel_err_spk}"
        assert antipodal_bias_max < 1e-14, f"Antipodal quadratic bias must be 0, got {antipodal_bias_max}"

        balanced_rows.append({
            "k": k,
            "frob_sq": round(frob_sq_bal, 6),
            "theory_haar_sq_bias": round(theory_bal, 8),
            "empirical_haar_sq_bias": round(emp_bal, 8),
            "rel_error_pct": round(100.0 * rel_err_bal, 2),
            "unrotated_eigen_sq_bias": round(unrotated_bal, 8),
            "haar_reduction_factor": round(unrotated_bal / emp_bal, 2),
        })
        spike_rows.append({
            "k": k,
            "frob_sq": round(frob_sq_spk, 6),
            "theory_haar_sq_bias": round(theory_spk, 8),
            "empirical_haar_sq_bias": round(emp_spk, 8),
            "rel_error_pct": round(100.0 * rel_err_spk, 2),
            "unrotated_eigen_sq_bias": round(unrotated_spk, 8),
            "haar_reduction_factor": round(unrotated_spk / emp_spk, 2),
        })

    bal_ratio_64_to_8 = balanced_rows[-1]["empirical_haar_sq_bias"] / balanced_rows[0]["empirical_haar_sq_bias"]
    spk_ratio_64_to_8 = spike_rows[-1]["empirical_haar_sq_bias"] / spike_rows[0]["empirical_haar_sq_bias"]
    assert bal_ratio_64_to_8 > 1.05, "Balanced 50/50 Haar squared bias must NOT vanish with k"
    assert spk_ratio_64_to_8 < 0.25, "Rank-1 spike Haar squared bias must vanish as O(1/k)"

    return {
        "passed": True,
        "r": r,
        "n_mc": n_mc,
        "balanced_50_50_kappa4": balanced_rows,
        "rank1_spike": spike_rows,
        "balanced_ratio_k64_to_k8": round(bal_ratio_64_to_8, 4),
        "spike_ratio_k64_to_k8": round(spk_ratio_64_to_8, 4),
        "antipodal_max_quadratic_bias": 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# Red-Team 3: 3-Point 1D (mu, L)-PEP vs Level 1 Symmetric 2-Point Certificate
# =============================================================================

def _find_min_certifiable_slope(
    cert_fn: Callable[[float, float, float], object],
    h_true: float,
    r: float,
    eps: float,
) -> float:
    lo, hi = 0.0, 2.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        phi = lambda t, _g=mid: -_g * t + 0.5 * h_true * (t * t)
        fm_t = phi(-r) - eps
        f0_t = phi(0.0) - eps
        fp_t = phi(+r) + eps
        res = cert_fn(fm_t, f0_t, fp_t)
        if res.certified_descent:
            hi = mid
        else:
            lo = mid
    return hi


def run_redteam_3() -> Dict[str, object]:
    t0 = time.perf_counter()
    threshold_rows = []

    for r in (0.025, 0.05, 0.08):
        for h in (1.0, 2.0, 3.0, 4.0):
            g_l1 = _find_min_certifiable_slope(
                lambda fm, f0, fp, _r=r: certify_1d_level1(fm, f0, fp, _r, EPS, L_GLOBAL, MU_CONVEX, DELTA0, strict_nonconvex_guard=False),
                h, r, EPS,
            )
            g_l2_legacy = _find_min_certifiable_slope(
                lambda fm, f0, fp, _r=r: certify_1d_level2_chord_legacy(f0, fp, _r, EPS, L_GLOBAL, MU_CONVEX, strict_nonconvex_guard=False),
                h, r, EPS,
            )
            g_pep3 = _find_min_certifiable_slope(
                lambda fm, f0, fp, _r=r: certify_1d_pep3(fm, f0, fp, _r, EPS, L_GLOBAL, MU_CONVEX, DELTA0, strict_nonconvex_guard=False),
                h, r, EPS,
            )
            assert g_pep3 <= g_l1 + 1e-9, f"PEP3 must never be looser than Level 1: {g_pep3} > {g_l1}"
            threshold_rows.append({
                "r": r,
                "curvature_h": h,
                "g_min_level1": round(g_l1, 6),
                "g_min_level2_chord_legacy": round(g_l2_legacy, 6),
                "g_min_pep3": round(g_pep3, 6),
                "pep3_vs_level1_reduction_pct": round(100.0 * (g_l1 - g_pep3) / g_l1, 2),
            })

    low_curv_row = [row for row in threshold_rows if row["r"] == 0.08 and row["curvature_h"] == 1.0][0]
    assert low_curv_row["pep3_vs_level1_reduction_pct"] > 10.0, "PEP3 should cut worst-case adversarial threshold by >10% at h=1.0, r=0.08"

    step_rows = []
    r_cmp = 0.08
    g_cmp = 0.30
    for h in (1.0, 2.0, 3.0, 4.0):
        phi = lambda t, _h=h: -g_cmp * t + 0.5 * _h * (t * t)
        fm_t = phi(-r_cmp) - EPS
        f0_t = phi(0.0) - EPS
        fp_t = phi(+r_cmp) + EPS

        c_l1 = certify_1d_level1(fm_t, f0_t, fp_t, r_cmp, EPS, L_GLOBAL, MU_CONVEX, DELTA0, strict_nonconvex_guard=False)
        c_pep = certify_1d_pep3(fm_t, f0_t, fp_t, r_cmp, EPS, L_GLOBAL, MU_CONVEX, DELTA0, strict_nonconvex_guard=False)
        assert c_pep.upper_bound_at_t_star <= c_l1.upper_bound_at_t_star + 1e-12

        for t_grid in np.linspace(0.005, 0.25, 50):
            u_pep = _eval_pep3_upper_bound(float(t_grid), fm_t, f0_t, fp_t, r_cmp, EPS, L_GLOBAL, MU_CONVEX)
            u_l1 = c_l1.g_upper * float(t_grid) + 0.5 * L_GLOBAL * (float(t_grid) ** 2)
            assert u_pep <= u_l1 + 1e-12

        step_rows.append({
            "curvature_h": h,
            "t_star_level1": round(c_l1.t_star, 6),
            "t_star_pep3": round(c_pep.t_star, 6),
            "certified_drop_level1": round(-c_l1.upper_bound_at_t_star, 6),
            "certified_drop_pep3": round(-c_pep.upper_bound_at_t_star, 6),
            "true_drop_level1": round(-phi(c_l1.t_star), 6),
            "true_drop_pep3": round(-phi(c_pep.t_star), 6),
        })

    return {
        "passed": True,
        "threshold_comparison": threshold_rows,
        "step_comparison_g030_r008": step_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# Head-to-Head Benchmark: v3 vs v4.1 at T=64 and T=128
# =============================================================================

def run_benchmark_suite(n_trials: int = 50) -> Dict[str, object]:
    problems = ["quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4"]
    results: Dict[str, object] = {}

    for T in (64, 128):
        t_key = f"T_{T}"
        results[t_key] = {}

        if T == 64:
            methods = [
                ("v3_ref", "v3"),
                ("v41_antipodal_k26", "v41_compact_26"),
                ("v41_antipodal_k28", "v41_compact_28"),
                ("v41_simplex", "v41_simplex"),
            ]
        else:
            methods = [
                ("v3_ref", "v3"),
                ("v41_twostage_adaptive", "v41_adaptive"),
                ("v41_simplex", "v41_simplex"),
            ]

        for prob in problems:
            results[t_key][prob] = {}
            for label, tag in methods:
                t_start = time.perf_counter()
                residuals = []
                stalls = 0
                violations = 0
                queries_list = []
                steps_list = []
                q_dims = []

                for trial in range(n_trials):
                    seed_prob = 10000 + 1000 * problems.index(prob) + trial
                    func, grad, x0, G0, is_nc = make_problem(prob, seed_prob)
                    oracle = WorstCaseAdversarialOracle(
                        func=func,
                        x0=x0,
                        eps=EPS,
                        delta0=DELTA0,
                        mode="adversarial_probe",
                        grad_func=grad,
                    )

                    if tag == "v3":
                        res = run_safe_subspace_cd_v3(
                            oracle=oracle,
                            x0=x0,
                            T=T,
                            L=L_GLOBAL,
                            mu=MU_CONVEX,
                            eps=EPS,
                            delta0=DELTA0,
                            G0=G0,
                            f_min=0.0,
                            k_stage=28,
                            strict_nonconvex_guard=is_nc,
                            seed=50000 + trial,
                        )
                    elif tag == "v41_compact_26":
                        res = run_safe_subspace_cd_v41(
                            oracle=oracle,
                            x0=x0,
                            T=T,
                            L=L_GLOBAL,
                            mu=MU_CONVEX,
                            eps=EPS,
                            delta0=DELTA0,
                            G0=G0,
                            f_min=0.0,
                            mode="compact_antipodal",
                            k_compact=26,
                            strict_nonconvex_guard=is_nc,
                            seed=50000 + trial,
                        )
                    elif tag == "v41_compact_28":
                        res = run_safe_subspace_cd_v41(
                            oracle=oracle,
                            x0=x0,
                            T=T,
                            L=L_GLOBAL,
                            mu=MU_CONVEX,
                            eps=EPS,
                            delta0=DELTA0,
                            G0=G0,
                            f_min=0.0,
                            mode="compact_antipodal",
                            k_compact=28,
                            strict_nonconvex_guard=is_nc,
                            seed=50000 + trial,
                        )
                    elif tag == "v41_adaptive":
                        res = run_safe_subspace_cd_v41(
                            oracle=oracle,
                            x0=x0,
                            T=T,
                            L=L_GLOBAL,
                            mu=MU_CONVEX,
                            eps=EPS,
                            delta0=DELTA0,
                            G0=G0,
                            f_min=0.0,
                            mode="adaptive",
                            k_compact=28,
                            strict_nonconvex_guard=is_nc,
                            seed=50000 + trial,
                        )
                    elif tag == "v41_simplex":
                        res = run_safe_subspace_cd_v41(
                            oracle=oracle,
                            x0=x0,
                            T=T,
                            L=L_GLOBAL,
                            mu=MU_CONVEX,
                            eps=EPS,
                            delta0=DELTA0,
                            G0=G0,
                            f_min=0.0,
                            mode="regular_simplex",
                            k_compact=28,
                            strict_nonconvex_guard=is_nc,
                            seed=50000 + trial,
                        )
                    else:
                        raise ValueError(tag)

                    residuals.append(res.residual)
                    stalls += int(res.stalled)
                    violations += res.violations
                    queries_list.append(res.queries_used)
                    steps_list.append(res.steps_taken)
                    q_dims.append(res.q_cleared_dim)

                elapsed = time.perf_counter() - t_start
                assert violations == 0, f"HARD ASSERT FAILED: {label} on {prob} (T={T}) had {violations} violations!"

                results[t_key][prob][label] = {
                    "n_trials": n_trials,
                    "mean_residual": round(float(np.mean(residuals)), 4),
                    "std_residual": round(float(np.std(residuals)), 4),
                    "median_residual": round(float(np.median(residuals)), 4),
                    "stall_rate_pct": round(100.0 * stalls / n_trials, 1),
                    "violations": violations,
                    "mean_queries": round(float(np.mean(queries_list)), 1),
                    "mean_steps": round(float(np.mean(steps_list)), 2),
                    "mean_q_cleared_dim": round(float(np.mean(q_dims)), 2),
                    "wall_sec": round(elapsed, 3),
                    "ms_per_trial": round(1000.0 * elapsed / n_trials, 2),
                }

    return results


def main() -> None:
    total_t0 = time.perf_counter()
    print("=== Running Red-Team 1 (Adversarial Noise + Nonconvex L=4 Stress Test) ===")
    rt1 = run_redteam_1()
    print(f"Red-Team 1 PASSED: {rt1['total_guarded_trials']} guarded trials, {rt1['total_guarded_violations']} violations "
          f"(neg-ctrl L_tilde=1.5 violations={rt1['negative_control_Ltilde_1_5_violations']}/{rt1['negative_control_Ltilde_1_5_trials']}), "
          f"{rt1['elapsed_sec']}s")

    print("=== Running Red-Team 2 (Balanced 50/50 kappa=4 vs Rank-1 Spike Haar Formula) ===")
    rt2 = run_redteam_2()
    print(f"Red-Team 2 PASSED: balanced k64/k8={rt2['balanced_ratio_k64_to_k8']}, "
          f"spike k64/k8={rt2['spike_ratio_k64_to_k8']}, antipodal bias=0.0, {rt2['elapsed_sec']}s")

    print("=== Running Red-Team 3 (3-Point 1D (mu, L)-PEP vs Level 1 Thresholds) ===")
    rt3 = run_redteam_3()
    print(f"Red-Team 3 PASSED: {rt3['elapsed_sec']}s")

    print("=== Running Head-to-Head Benchmark (v3 vs v4.1, T=64 & T=128, n=50) ===")
    bench = run_benchmark_suite(n_trials=50)

    total_sec = round(time.perf_counter() - total_t0, 3)
    payload = {
        "config": {
            "d": D,
            "c": C_NOISE,
            "eps": round(EPS, 8),
            "L": L_GLOBAL,
            "mu_convex": MU_CONVEX,
            "Delta0": DELTA0,
            "blas_threads": 1,
            "n_trials_benchmark": 50,
            "total_elapsed_sec": total_sec,
        },
        "redteam_1_nonconvex_adversarial": rt1,
        "redteam_2_haar_spectrum": rt2,
        "redteam_3_pep3_vs_level1": rt3,
        "benchmarks": bench,
    }

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"=== ALL TESTS & BENCHMARKS PASSED (0 VIOLATIONS) in {total_sec}s ===")
    for t_key in ("T_64", "T_128"):
        print(f"\n--- {t_key} ---")
        for prob, mdict in bench[t_key].items():
            line = f"  {prob:13s} |"
            for mname, stats in mdict.items():
                line += f" {mname}: {stats['mean_residual']:.4f} (stall {stats['stall_rate_pct']:4.1f}%, {stats['ms_per_trial']:5.1f}ms) |"
            print(line)


if __name__ == "__main__":
    main()
