"""Reproducible Benchmark Suite for Safe Zeroth-Order Optimization (v3).

Runs:
  1. NonQuadOdd4 boundary & 3rd-order odd remainder verification.
  2. Mathematical Stress Tests (10,000 non-convex L=4 adversarial tests each,
     hard-asserting 0 safety violations):
       - Exact Variational 2-Point L-Smooth Ray Certificate
       - Exact Multi-Ray Cauchy-Schwarz CD Subspace Certificate
       - Exact Multi-Chunk Orthogonal Simplex Subspace Certificate
  3. Main Benchmark Regimes (d=128, T=64, c=0.02, L=4, N=50 trials per cell)
     comparing FixedBatch-LS, Sec31, SafeAdaptiveCD-v2, and SafeSubspaceCD-v3:
       - core_hard_adversarial: Delta0=0.02592, WorstCaseAdversarialOracle
       - high_snr_adversarial:  Delta0=0.25,    WorstCaseAdversarialOracle
       - aux_hard_random_noise: Delta0=0.02592, RandomNoiseOracle
  4. Budget & Subspace Chunk-Size Ablation Study (Delta0=0.02592,
     WorstCaseAdversarialOracle, N=50 trials per cell):
       - T in {64, 128, 256}
       - Sec31 vs SafeAdaptiveCD-v2 vs SafeSubspaceCD-v3(k_stage in {16, 28, 60})
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple
import numpy as np

from improved_algo import (
    NonQuadOdd4Objective,
    RandomNoiseOracle,
    WorstCaseAdversarialOracle,
    eval_subspace_cd_certificate,
    eval_subspace_simplex_certificate,
    eval_variational_ray_certificate,
    fixed_batch_ls,
    make_objective,
    make_regular_simplex_in_basis,
    safe_adaptive_cd_v2,
    safe_subspace_cd_v3,
    sec31_baseline,
)


D = 128
T = 64
C_NOISE = 0.02
EPS = C_NOISE / np.sqrt(D)
L_SMOOTH = 4.0
N_TRIALS = 50
OBJECTIVES = ["quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4"]
MAIN_ALGOS = [
    "FixedBatch-LS",
    "Sec31",
    "SafeAdaptiveCD-v2",
    "SafeSubspaceCD-v3",
]


def run_algorithm(
    name: str,
    oracle: Any,
    rng: np.random.Generator,
    k_stage: int = 28,
) -> np.ndarray:
    if name == "FixedBatch-LS":
        return fixed_batch_ls(oracle, D, L_SMOOTH, rng)
    if name == "Sec31":
        return sec31_baseline(oracle, D, L_SMOOTH, rng)
    if name == "SafeAdaptiveCD-v2":
        return safe_adaptive_cd_v2(oracle, D, L_SMOOTH, rng)
    if name == "SafeSubspaceCD-v3":
        return safe_subspace_cd_v3(
            oracle, D, L_SMOOTH, rng, k_stage=k_stage
        )
    raise ValueError(f"Unknown algorithm: {name}")


def summarize_trials(
    reductions_pct: List[float],
    rel_residuals: List[float],
    violations: int,
    queries_list: List[int],
) -> Dict[str, Any]:
    arr = np.asarray(reductions_pct, dtype=np.float64)
    res_arr = np.asarray(rel_residuals, dtype=np.float64)
    q_arr = np.asarray(queries_list, dtype=np.float64)
    n = len(arr)
    return {
        "n_trials": n,
        "safety_violation_count": int(violations),
        "safety_violation_rate_pct": round(100.0 * violations / n, 4),
        "mean_rel_residual": round(float(np.mean(res_arr)), 5),
        "median_rel_residual": round(float(np.median(res_arr)), 5),
        "mean_gap_reduction_pct": round(float(np.mean(arr)), 4),
        "std_gap_reduction_pct": round(float(np.std(arr)), 4),
        "min_gap_reduction_pct": round(float(np.min(arr)), 4),
        "p10_gap_reduction_pct": round(float(np.percentile(arr, 10)), 4),
        "median_gap_reduction_pct": round(float(np.median(arr)), 4),
        "max_gap_reduction_pct": round(float(np.max(arr)), 4),
        "stuck_at_0_rate_pct": round(float(np.mean(arr <= 1e-9) * 100.0), 2),
        "mean_queries": round(float(np.mean(q_arr)), 2),
        "max_queries": int(np.max(q_arr)),
    }


def run_regime(
    regime_name: str,
    delta0: float,
    oracle_type: str,
    budget: int = T,
    algos: List[str] = MAIN_ALGOS,
    n_trials: int = N_TRIALS,
) -> Dict[str, Any]:
    regime_results: Dict[str, Any] = {
        "regime": regime_name,
        "d": D,
        "T": budget,
        "c": C_NOISE,
        "eps": round(float(EPS), 8),
        "L": L_SMOOTH,
        "delta0": delta0,
        "oracle": oracle_type,
        "n_trials": n_trials,
        "objectives": {},
    }

    for obj_kind in OBJECTIVES:
        obj_res: Dict[str, Any] = {}
        for algo_name in algos:
            reductions: List[float] = []
            rel_residuals: List[float] = []
            violations = 0
            queries_used: List[int] = []
            for seed in range(n_trials):
                rng_prob = np.random.default_rng(10_000 + seed)
                obj = make_objective(obj_kind, D, delta0, rng_prob)
                f0 = obj.f(np.zeros(D, dtype=np.float64))
                assert abs(f0 - delta0) < 1e-10, (
                    f"Delta0 mismatch on {obj_kind}: {f0} vs {delta0}"
                )

                if oracle_type == "WorstCaseAdversarialOracle":
                    oracle = WorstCaseAdversarialOracle(
                        obj, EPS, budget=budget
                    )
                elif oracle_type == "RandomNoiseOracle":
                    rng_noise = np.random.default_rng(30_000 + seed)
                    oracle = RandomNoiseOracle(
                        obj, EPS, budget=budget, rng=rng_noise
                    )
                else:
                    raise ValueError(f"Unknown oracle: {oracle_type}")

                rng_algo = np.random.default_rng(20_000 + seed)
                x_out = run_algorithm(algo_name, oracle, rng_algo)
                f_out = obj.f(x_out)
                if f_out > f0 + 1e-12:
                    violations += 1
                rel_res = f_out / f0
                gap_red = (f0 - f_out) / f0 * 100.0
                rel_residuals.append(rel_res)
                reductions.append(gap_red)
                queries_used.append(oracle.calls)

            assert violations == 0, (
                f"SAFETY VIOLATION in {regime_name}/{obj_kind}/{algo_name}: "
                f"{violations}/{n_trials}"
            )
            obj_res[algo_name] = summarize_trials(
                reductions, rel_residuals, violations, queries_used
            )
        regime_results["objectives"][obj_kind] = obj_res
    return regime_results


def run_budget_k_ablation(
    delta0: float = 0.02592,
    budgets: Tuple[int, ...] = (64, 128, 256),
    k_values: Tuple[int, ...] = (16, 28, 60),
    n_trials: int = N_TRIALS,
) -> Dict[str, Any]:
    """Ablate budget T in {64, 128, 256} and subspace chunk size k_stage."""
    ablation: Dict[str, Any] = {
        "d": D,
        "c": C_NOISE,
        "eps": round(float(EPS), 8),
        "L": L_SMOOTH,
        "delta0": delta0,
        "oracle": "WorstCaseAdversarialOracle",
        "n_trials": n_trials,
        "budgets": {},
    }
    configs = [("Sec31", None)] + [
        (f"SafeSubspaceCD-v3(k={k})", k) for k in k_values
    ]
    for budget in budgets:
        b_res: Dict[str, Any] = {}
        for obj_kind in OBJECTIVES:
            o_res: Dict[str, Any] = {}
            for label, k_val in configs:
                reductions: List[float] = []
                rel_residuals: List[float] = []
                violations = 0
                queries_used: List[int] = []
                for seed in range(n_trials):
                    rng_prob = np.random.default_rng(10_000 + seed)
                    obj = make_objective(obj_kind, D, delta0, rng_prob)
                    f0 = obj.f(np.zeros(D, dtype=np.float64))
                    oracle = WorstCaseAdversarialOracle(
                        obj, EPS, budget=budget
                    )
                    rng_algo = np.random.default_rng(20_000 + seed)
                    if k_val is None:
                        x_out = sec31_baseline(oracle, D, L_SMOOTH, rng_algo)
                    else:
                        x_out = safe_subspace_cd_v3(
                            oracle, D, L_SMOOTH, rng_algo, k_stage=k_val
                        )
                    f_out = obj.f(x_out)
                    if f_out > f0 + 1e-12:
                        violations += 1
                    rel_residuals.append(f_out / f0)
                    reductions.append((f0 - f_out) / f0 * 100.0)
                    queries_used.append(oracle.calls)

                assert violations == 0, (
                    f"SAFETY VIOLATION in ablation T={budget}/{obj_kind}/{label}"
                )
                o_res[label] = summarize_trials(
                    reductions, rel_residuals, violations, queries_used
                )
            b_res[obj_kind] = o_res
        ablation["budgets"][str(budget)] = b_res
    return ablation


def verify_nonquad_properties() -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    obj = NonQuadOdd4Objective(D, 0.02592, rng, w=3.0)
    f0 = obj.f(np.zeros(D))
    z_peak = 1.0 / (obj.w * np.sqrt(3.0))
    x_peak = obj.x_star + z_peak
    h_peak = obj.hess_diag(x_peak)
    h_origin = obj.hess_diag(np.zeros(D))
    u = rng.normal(size=D)
    u /= np.linalg.norm(u)
    h = 0.20
    cd_slope = (obj.f(h * u) - obj.f(-h * u)) / (2.0 * h)
    true_slope = float(np.dot(obj.grad(np.zeros(D)), u))
    return {
        "f_at_origin": round(f0, 10),
        "f_at_x_star": round(obj.f(obj.x_star), 12),
        "max_hessian_at_boundary": round(float(np.max(h_peak)), 8),
        "min_hessian_at_origin": round(float(np.min(h_origin)), 6),
        "max_hessian_at_origin": round(float(np.max(h_origin)), 6),
        "odd_remainder_cd_bias_at_h02": round(abs(cd_slope - true_slope), 6),
    }


def stress_test_variational_certificate(n_tests: int = 10_000) -> Dict[str, Any]:
    """Verify 0.0% violation on worst-case non-convex L=4 extremal functions."""
    rng = np.random.default_rng(999)
    violations = 0
    certified_count = 0
    for _ in range(n_tests):
        a = float(rng.uniform(0.005, 0.20))
        b = float(rng.uniform(0.010, 0.16))
        t_sw = float(rng.uniform(-0.5 * a, b))
        u0 = float(rng.uniform(-0.35, 0.15))

        def antideriv(x: float) -> float:
            if x <= t_sw:
                return u0 * x + 0.5 * L_SMOOTH * x * x
            u_sw = u0 + L_SMOOTH * t_sw
            dx = x - t_sw
            return (
                u0 * t_sw
                + 0.5 * L_SMOOTH * t_sw * t_sw
                + u_sw * dx
                - 0.5 * L_SMOOTH * dx * dx
            )

        def phi(t: float) -> float:
            return antideriv(t) - antideriv(0.0)

        # Worst-case noise trying to trick certificate into unsafe step
        y_minus = phi(-a) + EPS
        y_plus = phi(b) - EPS
        h_est = float(rng.uniform(0.8, 4.0))
        cert, alpha, _ = eval_variational_ray_certificate(
            y_minus, y_plus, a, b, EPS, L_SMOOTH, h_est=h_est
        )
        if cert:
            certified_count += 1
            if phi(alpha) > 1e-11:
                violations += 1

    assert violations == 0, f"Variational cert violation: {violations}/{n_tests}"
    return {
        "n_adversarial_nonconvex_tests": n_tests,
        "certified_steps": certified_count,
        "safety_violations": violations,
        "violation_rate_pct": round(100.0 * violations / n_tests, 6),
    }


def stress_test_subspace_certificates(n_tests: int = 10_000) -> Dict[str, Any]:
    """10,000 non-convex L=4 multi-dim adversarial tests for v3 subspace certs.

    Constructs non-convex globally L=4 smooth objectives:
        f(x) = g^T x + 0.5 * x^T H x + sum_j (a_j / w^2) * (1 - cos(w * x_j))
    whose Hessian eigenvalues lie strictly in [-4, +4] (genuinely non-convex!),
    with worst-case noise trying to inflate ||g_hat|| and trick certification.
    """
    rng = np.random.default_rng(2026)
    cd_certs, cd_viols = 0, 0
    simp_certs, simp_viols = 0, 0
    dim = 16

    for _ in range(n_tests):
        k = int(rng.integers(2, 11))
        # Non-convex diagonal Hessian + sinusoidal term bounded by |f''| <= L=4
        eigs = rng.uniform(-2.5, 2.5, size=dim)
        # Remaining curvature budget for cos term: |a_j| <= 4 - |eigs_j|
        a_cos = rng.uniform(-1.0, 1.0, size=dim) * (L_SMOOTH - np.abs(eigs))
        w_cos = float(rng.uniform(1.5, 4.0))
        g0 = rng.normal(size=dim) * float(rng.uniform(0.15, 0.8))

        def f_nc(x: np.ndarray) -> float:
            return float(
                np.dot(g0, x)
                + 0.5 * np.sum(eigs * x * x)
                + np.sum((a_cos / (w_cos * w_cos)) * (1.0 - np.cos(w_cos * x)))
            )

        # 1. Test CD multi-ray subspace certificate
        raw = rng.normal(size=(dim, k))
        u_mat, _ = np.linalg.qr(raw)
        h_cd = float(rng.uniform(0.015, 0.12))
        h_vec = np.full(k, h_cd, dtype=np.float64)
        g_comp = np.empty(k, dtype=np.float64)
        for i in range(k):
            u = u_mat[:, i]
            diff = f_nc(h_cd * u) - f_nc(-h_cd * u)
            # Adversary inflates |diff| by +2*eps to try to fool certificate
            sgn = 1.0 if diff >= 0.0 else -1.0
            g_comp[i] = (diff + 2.0 * EPS * sgn) / (2.0 * h_cd)
        cert_cd, v_cd, alpha_cd, _ = eval_subspace_cd_certificate(
            u_mat, g_comp, h_vec, EPS, L_SMOOTH
        )
        if cert_cd:
            cd_certs += 1
            if f_nc(alpha_cd * v_cd) > 1e-11:
                cd_viols += 1

        # 2. Test regular-simplex subspace certificate
        h_simp = float(rng.uniform(0.015, 0.12))
        s_mat = make_regular_simplex_in_basis(u_mat)
        ys = np.array([f_nc(h_simp * s_mat[:, j]) for j in range(k + 1)])
        # Adversary aligns noise with s_mat^T g0 to maximally inflate ||g_hat||
        proj_sgn = np.where((s_mat.T @ g0) >= 0.0, 1.0, -1.0)
        ys_adv = ys + EPS * proj_sgn
        g_simp = (k / ((k + 1) * h_simp)) * (s_mat @ ys_adv)
        cert_s, v_s, alpha_s, _ = eval_subspace_simplex_certificate(
            g_simp, [(k, h_simp)], EPS, L_SMOOTH
        )
        if cert_s:
            simp_certs += 1
            if f_nc(alpha_s * v_s) > 1e-11:
                simp_viols += 1

    assert cd_viols == 0, f"CD subspace cert violation: {cd_viols}/{n_tests}"
    assert simp_viols == 0, f"Simplex cert violation: {simp_viols}/{n_tests}"
    return {
        "n_adversarial_nonconvex_tests": n_tests,
        "cd_subspace_certified_steps": cd_certs,
        "cd_subspace_safety_violations": cd_viols,
        "simplex_subspace_certified_steps": simp_certs,
        "simplex_subspace_safety_violations": simp_viols,
        "violation_rate_pct": 0.0,
    }


def print_summary_table(res: Dict[str, Any]) -> None:
    print(
        f"\n=== {res['regime']} | Delta0={res['delta0']} | T={res['T']} | "
        f"Oracle={res['oracle']} (N={res['n_trials']}) ==="
    )
    header = (
        f"{'Objective':13s} | {'Algorithm':18s} | {'Viol':4s} | "
        f"{'RelRes':7s} | {'Mean%':6s} | {'P10%':6s} | {'Stuck%':6s} | {'Q':4s}"
    )
    print(header)
    print("-" * len(header))
    for obj_kind in OBJECTIVES:
        for algo_name in MAIN_ALGOS:
            m = res["objectives"][obj_kind][algo_name]
            print(
                f"{obj_kind:13s} | {algo_name:18s} | "
                f"{m['safety_violation_count']:4d} | "
                f"{m['mean_rel_residual']:7.4f} | "
                f"{m['mean_gap_reduction_pct']:5.2f}% | "
                f"{m['p10_gap_reduction_pct']:5.2f}% | "
                f"{m['stuck_at_0_rate_pct']:5.1f}% | "
                f"{m['mean_queries']:4.1f}"
            )


def print_ablation_table(ablation: Dict[str, Any]) -> None:
    print(
        f"\n=== Budget & Subspace k Ablation | Delta0={ablation['delta0']} | "
        f"WorstCaseAdversarialOracle (N={ablation['n_trials']}) ==="
    )
    header = (
        f"{'T':4s} | {'Objective':13s} | {'Config':26s} | "
        f"{'RelRes':7s} | {'Mean%':6s} | {'Stuck%':6s} | {'Q':5s} | {'Viol':4s}"
    )
    print(header)
    print("-" * len(header))
    for b_str, b_res in ablation["budgets"].items():
        for obj_kind in OBJECTIVES:
            for cfg, m in b_res[obj_kind].items():
                print(
                    f"{b_str:4s} | {obj_kind:13s} | {cfg:26s} | "
                    f"{m['mean_rel_residual']:7.4f} | "
                    f"{m['mean_gap_reduction_pct']:5.2f}% | "
                    f"{m['stuck_at_0_rate_pct']:5.1f}% | "
                    f"{m['mean_queries']:5.1f} | "
                    f"{m['safety_violation_count']:4d}"
                )


def main() -> None:
    t0 = time.time()
    nonquad_check = verify_nonquad_properties()
    ray_stress = stress_test_variational_certificate(10_000)
    subspace_stress = stress_test_subspace_certificates(10_000)

    core_hard = run_regime(
        "core_hard_adversarial", 0.02592, "WorstCaseAdversarialOracle"
    )
    high_snr = run_regime(
        "high_snr_adversarial", 0.25, "WorstCaseAdversarialOracle"
    )
    aux_random = run_regime(
        "aux_hard_random_noise", 0.02592, "RandomNoiseOracle"
    )
    ablation = run_budget_k_ablation(
        delta0=0.02592, budgets=(64, 128, 256), k_values=(16, 28, 60)
    )

    elapsed = round(time.time() - t0, 2)
    output = {
        "metadata": {
            "version": "v3",
            "date": "2026-12-15",
            "d": D,
            "T": T,
            "c": C_NOISE,
            "eps": round(float(EPS), 8),
            "L": L_SMOOTH,
            "n_trials_per_cell": N_TRIALS,
            "elapsed_seconds": elapsed,
        },
        "nonquad_odd4_verification": nonquad_check,
        "variational_certificate_stress_test": ray_stress,
        "subspace_certificates_stress_test": subspace_stress,
        "regimes": {
            "core_hard_adversarial": core_hard,
            "high_snr_adversarial": high_snr,
            "aux_hard_random_noise": aux_random,
        },
        "budget_k_ablation": ablation,
    }

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)

    print("NonQuadOdd4 verification:", nonquad_check)
    print("Variational 1D certificate stress test:", ray_stress)
    print("Subspace certificates stress test:", subspace_stress)
    print_summary_table(core_hard)
    print_summary_table(high_snr)
    print_summary_table(aux_random)
    print_ablation_table(ablation)
    print(f"\nSaved results to {out_path} in {elapsed}s.")


if __name__ == "__main__":
    main()
