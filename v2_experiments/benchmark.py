"""Reproducible Benchmark Suite for Safe Zeroth-Order Optimization (v2).

Runs 50 independent trials per (regime, objective, algorithm) across:
  1. Core Hard Regime: d=128, T=64, c=0.02, Delta0=0.02592 (WorstCaseAdversarial)
  2. High-SNR Regime:  d=128, T=64, c=0.02, Delta0=0.25    (WorstCaseAdversarial)
  3. Auxiliary Random: d=128, T=64, c=0.02, Delta0=0.02592 (RandomNoiseOracle)
  4. Mathematical Stress Test: 10,000 non-convex piecewise-quadratic L=4 extremal
     functions verifying 0.0% safety violation of the variational ray certificate.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List
import numpy as np

from improved_algo import (
    NonQuadOdd4Objective,
    RandomNoiseOracle,
    WorstCaseAdversarialOracle,
    eval_variational_ray_certificate,
    fixed_batch_ls,
    make_objective,
    safe_adaptive_cd_v2,
    sec31_baseline,
)


D = 128
T = 64
C_NOISE = 0.02
EPS = C_NOISE / np.sqrt(D)
L_SMOOTH = 4.0
N_TRIALS = 50
OBJECTIVES = ["quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4"]


def run_algorithm(name: str, oracle: Any, rng: np.random.Generator) -> np.ndarray:
    if name == "FixedBatch-LS":
        return fixed_batch_ls(oracle, D, L_SMOOTH, rng)
    if name == "Sec31":
        return sec31_baseline(oracle, D, L_SMOOTH, rng)
    if name == "SafeAdaptiveCD-v2":
        return safe_adaptive_cd_v2(oracle, D, L_SMOOTH, rng)
    raise ValueError(f"Unknown algorithm: {name}")


def summarize_trials(
    reductions_pct: List[float],
    violations: int,
    queries_list: List[int],
) -> Dict[str, Any]:
    arr = np.asarray(reductions_pct, dtype=np.float64)
    q_arr = np.asarray(queries_list, dtype=np.float64)
    n = len(arr)
    return {
        "n_trials": n,
        "safety_violation_count": int(violations),
        "safety_violation_rate_pct": round(100.0 * violations / n, 4),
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
    n_trials: int = N_TRIALS,
) -> Dict[str, Any]:
    algos = ["FixedBatch-LS", "Sec31", "SafeAdaptiveCD-v2"]
    regime_results: Dict[str, Any] = {
        "regime": regime_name,
        "d": D,
        "T": T,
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
                    oracle = WorstCaseAdversarialOracle(obj, EPS, budget=T)
                elif oracle_type == "RandomNoiseOracle":
                    rng_noise = np.random.default_rng(30_000 + seed)
                    oracle = RandomNoiseOracle(
                        obj, EPS, budget=T, rng=rng_noise
                    )
                else:
                    raise ValueError(f"Unknown oracle: {oracle_type}")

                rng_algo = np.random.default_rng(20_000 + seed)
                x_out = run_algorithm(algo_name, oracle, rng_algo)
                f_out = obj.f(x_out)
                if f_out > f0 + 1e-12:
                    violations += 1
                gap_red = (f0 - f_out) / f0 * 100.0
                reductions.append(gap_red)
                queries_used.append(oracle.calls)

            obj_res[algo_name] = summarize_trials(
                reductions, violations, queries_used
            )
        regime_results["objectives"][obj_kind] = obj_res
    return regime_results


def verify_nonquad_properties() -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    obj = NonQuadOdd4Objective(D, 0.02592, rng, w=3.0)
    f0 = obj.f(np.zeros(D))
    # Peak of 2*w*z / (1 + (w*z)^2)^2 is at z = +1/(w*sqrt(3))
    z_peak = 1.0 / (obj.w * np.sqrt(3.0))
    x_peak = obj.x_star + z_peak
    h_peak = obj.hess_diag(x_peak)
    h_origin = obj.hess_diag(np.zeros(D))
    # Check genuine 3rd-order odd asymmetry along random unit direction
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
        # Build exact extremal C^1 piecewise-quadratic L-smooth function:
        # u'(t) = +L on [-a, t_switch], -L on [t_switch, b] (non-convex!)
        t_sw = float(rng.uniform(-0.5 * a, b))
        u0 = float(rng.uniform(-0.35, 0.15))

        def phi(t: float) -> float:
            # Integrate u(s) from 0 to t where u(s) = u0 + L*s (s<=t_sw)
            # and u(s) = u(t_sw) - L*(s - t_sw) (s > t_sw)
            # Use exact analytic piecewise integral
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
            return antideriv(t) - antideriv(0.0)

        # Worst-case noise trying to trick certificate into unsafe step:
        # adversary makes y_minus as LARGE as possible (+eps) and
        # y_plus as SMALL as possible (-eps)!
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
    return {
        "n_adversarial_nonconvex_tests": n_tests,
        "certified_steps": certified_count,
        "safety_violations": violations,
        "violation_rate_pct": round(100.0 * violations / n_tests, 6),
    }


def print_summary_table(res: Dict[str, Any]) -> None:
    print(
        f"\n=== {res['regime']} | Delta0={res['delta0']} | "
        f"Oracle={res['oracle']} (N={res['n_trials']}) ==="
    )
    header = (
        f"{'Objective':13s} | {'Algorithm':18s} | {'Viol%':6s} | "
        f"{'Mean%':7s} | {'Min%':7s} | {'P10%':7s} | {'Stuck%':6s} | {'Q':4s}"
    )
    print(header)
    print("-" * len(header))
    for obj_kind in OBJECTIVES:
        for algo_name in ["FixedBatch-LS", "Sec31", "SafeAdaptiveCD-v2"]:
            m = res["objectives"][obj_kind][algo_name]
            print(
                f"{obj_kind:13s} | {algo_name:18s} | "
                f"{m['safety_violation_rate_pct']:5.1f}% | "
                f"{m['mean_gap_reduction_pct']:6.2f}% | "
                f"{m['min_gap_reduction_pct']:6.2f}% | "
                f"{m['p10_gap_reduction_pct']:6.2f}% | "
                f"{m['stuck_at_0_rate_pct']:5.1f}% | "
                f"{m['mean_queries']:4.1f}"
            )


def main() -> None:
    t0 = time.time()
    nonquad_check = verify_nonquad_properties()
    stress_check = stress_test_variational_certificate(10_000)

    core_hard = run_regime(
        "core_hard_adversarial", 0.02592, "WorstCaseAdversarialOracle", N_TRIALS
    )
    high_snr = run_regime(
        "high_snr_adversarial", 0.25, "WorstCaseAdversarialOracle", N_TRIALS
    )
    aux_random = run_regime(
        "aux_hard_random_noise", 0.02592, "RandomNoiseOracle", N_TRIALS
    )

    elapsed = round(time.time() - t0, 2)
    output = {
        "metadata": {
            "date": "2026-12-14",
            "d": D,
            "T": T,
            "c": C_NOISE,
            "eps": round(float(EPS), 8),
            "L": L_SMOOTH,
            "n_trials_per_cell": N_TRIALS,
            "elapsed_seconds": elapsed,
        },
        "nonquad_odd4_verification": nonquad_check,
        "variational_certificate_stress_test": stress_check,
        "regimes": {
            "core_hard_adversarial": core_hard,
            "high_snr_adversarial": high_snr,
            "aux_hard_random_noise": aux_random,
        },
    }

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)

    print("NonQuadOdd4 verification:", nonquad_check)
    print("Variational certificate stress test:", stress_check)
    print_summary_table(core_hard)
    print_summary_table(high_snr)
    print_summary_table(aux_random)
    print(f"\nSaved results to {out_path} in {elapsed}s.")


if __name__ == "__main__":
    main()
