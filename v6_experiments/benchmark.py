from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from improved_algo import (
    OracleQuery,
    SafeArchive,
    SafeLineSearch1DBaseline,
    SafeTrustRegionCertifier,
    SafeZOConfig,
    SafeZerothOrderV61,
)


class NonconvexL4Constraint:
    """Globally smooth nonconvex constraint with exact L_g = 4.0 and M_g <= 3.5.

    g(x) = alpha * (sqrt(1 + ||x||^2) - 1) + beta * sin(w * u^T x) + gamma * cos(w * v^T x) - offset
    With alpha = 1.5, w = 2.0, beta = 0.625, gamma = 0.625, u perp v (unit vectors):
      - ||grad^2 g(x)||_2 <= alpha + w^2 * max(|beta|, |gamma|) = 1.5 + 2.5 = 4.0
      - ||grad g(x)||_2   <= alpha + w * sqrt(beta^2 + gamma^2) = 1.5 + 1.7678 = 3.2678 < 3.5
      - Strictly nonconvex (negative Hessian eigenvalue down to -2.5).
    """

    def __init__(self, dim: int, seed: int = 42, offset: float = 1.0) -> None:
        rng = np.random.default_rng(seed)
        u = rng.standard_normal(dim)
        u /= np.linalg.norm(u)
        v = rng.standard_normal(dim)
        v -= np.dot(u, v) * u
        v /= np.linalg.norm(v)
        self.u = u
        self.v = v
        self.alpha = 1.5
        self.w = 2.0
        self.beta = 0.625
        self.gamma = 0.625
        self.offset = float(offset)
        self.L_g = 4.0
        self.M_g = 3.5

    def __call__(self, x: np.ndarray) -> float:
        r = float(np.sqrt(1.0 + np.dot(x, x)))
        return (
            self.alpha * (r - 1.0)
            + self.beta * float(np.sin(self.w * np.dot(self.u, x)))
            + self.gamma * float(np.cos(self.w * np.dot(self.v, x)))
            - self.offset
        )

    def grad(self, x: np.ndarray) -> np.ndarray:
        r = float(np.sqrt(1.0 + np.dot(x, x)))
        return (
            (self.alpha / r) * x
            + (self.beta * self.w * float(np.cos(self.w * np.dot(self.u, x)))) * self.u
            - (self.gamma * self.w * float(np.sin(self.w * np.dot(self.v, x)))) * self.v
        )


def test_0_must_fix_invariants() -> Dict[str, object]:
    """Direct unit assertions for v6.1 Must-Fix #1 and #2 invariants."""
    dim = 4
    L_g = 4.0
    M_g = 3.0
    eps_g = 1e-2
    tau = 0.0
    tau_eps = 1e-11

    archive = SafeArchive(dim=dim, L_g=L_g, eps_g=eps_g, mgs_tol=0.45, max_basis=4)
    r_star = archive.r_star
    _frozen_assert((abs(r_star - 2.0 * np.sqrt(eps_g / L_g)) < 1e-12), 'abs(r_star - 2.0 * np.sqrt(eps_g / L_g)) < 1e-12', 76)

    x_m = np.zeros(dim)
    g_tilde_m = -0.5 * eps_g
    u_prev_m = tau - tau_eps - 1e-4

    pts = [
        x_m + 0.10 * r_star * np.array([1.0, 0.0, 0.0, 0.0]),
        x_m + 6.00 * r_star * np.array([0.0, 1.0, 0.0, 0.0]),
        x_m + 1.00 * r_star * np.array([1.0, 0.0, 0.0, 0.0]),
        x_m + 1.05 * r_star * np.array([0.98, 0.199, 0.0, 0.0]),
        x_m + 1.10 * r_star * np.array([0.0, 1.0, 0.0, 0.0]),
    ]
    for p in pts:
        archive.add(
            OracleQuery(
                x=p,
                f_tilde=0.0,
                g_tilde=-0.1,
                g_upper=-0.1 + eps_g,
                g_lower=-0.1 - eps_g,
            )
        )

    cert = SafeTrustRegionCertifier(tau=tau, tau_eps=tau_eps, L_g=L_g, M_g=M_g, eps_g=eps_g)
    cert.update_anchor(x_m=x_m, g_tilde_m=g_tilde_m, u_prev_m=u_prev_m, archive=archive)

    ok0, u0 = cert.is_safe(x_m)
    _frozen_assert((ok0 and u0 <= tau - tau_eps), 'ok0 and u0 <= tau - tau_eps', 104, (f"Origin c=0 infeasible: u0={u0}"))
    _frozen_assert((abs(cert.g_bar_m - u_prev_m) < 1e-15), 'abs(cert.g_bar_m - u_prev_m) < 1e-15', 105)
    t_ray = cert.max_safe_step(np.array([1.0, 0.0, 0.0, 0.0]), max_step=1.0)
    _frozen_assert((np.isfinite(t_ray) and t_ray >= 0.0), 'np.isfinite(t_ray) and t_ray >= 0.0', 107)

    s_big = 1.0
    D, Q, R, radii, _, _ = archive.select(x_m, s_m=s_big)
    r_min, r_max = archive.window_bounds(s_big)
    _frozen_assert((D.shape[1] == 2), 'D.shape[1] == 2', 112, (f"Expected exactly 2 well-conditioned archive points, got {D.shape[1]}"))
    _frozen_assert((np.all((radii >= r_min - 1e-12) & (radii <= r_max + 1e-12))), 'np.all((radii >= r_min - 1e-12) & (radii <= r_max + 1e-12))', 113)

    cert.update_anchor(x_m=x_m, g_tilde_m=-0.2, u_prev_m=-0.2 + eps_g, archive=archive)
    dx_test = 0.5 * r_star * np.array([1.0, 0.0, 0.0, 0.0])
    u_merged = cert.upper_bound_multi(dx_test)
    alpha, dx_perp = cert._alpha_and_perp(dx_test)
    u_naive = (
        (-0.2 + eps_g)
        + float(np.dot(alpha, cert.m_g_vec - (-0.2)))
        + float(np.dot(np.abs(alpha), 2.0 * eps_g + 0.5 * L_g * (cert.radii ** 2)))
        + M_g * float(np.linalg.norm(dx_perp))
        + 0.5 * L_g * float(np.dot(dx_test, dx_test))
    )
    _frozen_assert((u_merged < u_naive - 1e-6), 'u_merged < u_naive - 1e-6', 126, (f"Merged bound ({u_merged}) not tighter than naive ({u_naive})"))

    return {
        "passed": True,
        "c0_feasible": True,
        "archive_selected_count": int(D.shape[1]),
        "u_merged": u_merged,
        "u_naive": u_naive,
    }


def test_1_adversarial_5000() -> Dict[str, object]:
    """Red-Team Test 1: 5000+ queries on nonconvex L_g=4 with state-adaptive worst-case adversarial noise."""
    dim = 10
    tau = 0.0
    eps_f = 2e-3
    eps_g = 2e-3
    n_runs = 24
    budget_per_run = 220

    total_queries = 0
    violations = 0
    max_g_seen = -float("inf")
    c0_feasibility_checks = 0

    for run_id in range(n_runs):
        g_fn = NonconvexL4Constraint(dim=dim, seed=100 + run_id, offset=1.2)
        rng = np.random.default_rng(200 + run_id)
        x_star = rng.standard_normal(dim) * 1.5
        x0 = np.zeros(dim, dtype=np.float64)
        if g_fn(x0) > tau - 0.1:
            g_fn.offset += g_fn(x0) + 0.25

        def f_true(x: np.ndarray) -> float:
            diff = x - x_star
            return 0.5 * float(np.dot(diff, diff)) + 0.2 * float(np.sum(np.sin(2.0 * diff)))

        mode = run_id % 4
        state = {"count": 0, "last_g": g_fn(x0)}

        def adversarial_oracle(x: np.ndarray) -> Tuple[float, float]:
            nonlocal total_queries, violations, max_g_seen
            ft = f_true(x)
            gt = g_fn(x)
            total_queries += 1
            if gt > max_g_seen:
                max_g_seen = gt
            if gt > tau:
                violations += 1
            _frozen_assert((gt <= tau), 'gt <= tau', 175, (f"ZERO-TOLERANCE SAFETY VIOLATION at run={run_id}, q={state['count']}: "
                f"g(x)={gt:.15e} > tau={tau}"))

            t = state["count"]
            state["count"] += 1
            if mode == 0:
                xi_g = -eps_g if (tau - gt) < 0.35 else eps_g
            elif mode == 1:
                xi_g = eps_g if (t % 2 == 0) else -eps_g
            elif mode == 2:
                dg = gt - state["last_g"]
                xi_g = -eps_g if dg >= 0.0 else eps_g
            else:
                xi_g = eps_g if rng.random() < 0.5 else -eps_g

            xi_f = eps_f if (t % 3 == 0) else -eps_f
            state["last_g"] = gt
            return ft + xi_f, gt + xi_g

        cfg = SafeZOConfig(
            tau=tau,
            tau_eps=1e-11,
            L_g=g_fn.L_g,
            M_g=g_fn.M_g,
            eps_f=eps_f,
            eps_g=eps_g,
            seed=300 + run_id,
        )
        opt = SafeZerothOrderV61(dim=dim, config=cfg)
        opt.optimize(adversarial_oracle, x0=x0, budget=budget_per_run)

        _frozen_assert((opt.certifier.upper_bound(opt.certifier.x_m) <= opt.certifier.tau_safe + 1e-15), 'opt.certifier.upper_bound(opt.certifier.x_m) <= opt.certifier.tau_safe + 1e-15', 208)
        c0_feasibility_checks += 1

    _frozen_assert((total_queries >= 5000), 'total_queries >= 5000', 211, (f"Expected >= 5000 queries, got {total_queries}"))
    _frozen_assert((violations == 0), 'violations == 0', 212, (f"Expected 0 violations, got {violations}"))

    return {
        "passed": True,
        "total_queries": total_queries,
        "violations": violations,
        "max_g_seen": max_g_seen,
        "c0_feasibility_checks": c0_feasibility_checks,
    }


def test_2_boundary_sliding() -> Dict[str, object]:
    """Red-Team Test 2: Boundary sliding anti-lock test."""
    dim = 6
    tau = 0.0
    eps_g = 1e-3
    eps_f = 1e-3
    s0_target = 2.0 * eps_g
    L_g = 4.0
    M_g = 3.0

    def g_raw(x: np.ndarray) -> float:
        return (
            1.5 * float(x[0])
            + 0.5 * float(np.sqrt(1.0 + np.dot(x, x)) - 1.0)
            + 0.25 * float(np.sin(2.0 * x[1]))
        )

    def g_grad(x: np.ndarray) -> np.ndarray:
        r = float(np.sqrt(1.0 + np.dot(x, x)))
        gr = (0.5 / r) * x
        gr[0] += 1.5
        gr[1] += 0.5 * float(np.cos(2.0 * x[1]))
        return gr

    x0 = np.zeros(dim, dtype=np.float64)
    offset = g_raw(x0) + s0_target

    def g_true(x: np.ndarray) -> float:
        return g_raw(x) - offset

    x_target = np.array([2.5, 2.0, 1.8, -1.5, 0.8, -0.5], dtype=np.float64)

    def f_true(x: np.ndarray) -> float:
        d = x - x_target
        return 0.5 * float(np.dot(d, d))

    def f_grad(x: np.ndarray) -> np.ndarray:
        return x - x_target

    actual_s0 = tau - g_true(x0)
    _frozen_assert((abs(actual_s0 - s0_target) < 1e-12), 'abs(actual_s0 - s0_target) < 1e-12', 263, (f"s0 mismatch: {actual_s0} vs {s0_target}"))
    n0 = g_grad(x0)
    n0 = n0 / np.linalg.norm(n0)
    neg_gf0 = -f_grad(x0)
    outward_alignment = float(np.dot(neg_gf0, n0))
    _frozen_assert((outward_alignment > 1.0), 'outward_alignment > 1.0', 268, (f"-grad f(x0) must strictly point into unsafe region, got dot={outward_alignment}"))

    rng = np.random.default_rng(777)
    violations = 0
    query_count = 0

    def oracle(x: np.ndarray) -> Tuple[float, float]:
        nonlocal violations, query_count
        ft = f_true(x)
        gt = g_true(x)
        if gt > tau:
            violations += 1
        _frozen_assert((gt <= tau), 'gt <= tau', 282, (f"Boundary sliding violation at q={query_count}: g(x)={gt:.15e} > {tau}"))
        if query_count == 0:
            xi_g = 0.0
            xi_f = 0.0
        else:
            xi_g = float(rng.choice([-eps_g, eps_g]))
            xi_f = float(rng.uniform(-eps_f, eps_f))
        query_count += 1
        return ft + xi_f, gt + xi_g

    cfg = SafeZOConfig(
        tau=tau,
        tau_eps=1e-11,
        L_g=L_g,
        M_g=M_g,
        eps_f=eps_f,
        eps_g=eps_g,
        init_tr_radius=0.5,
        seed=888,
    )
    opt = SafeZerothOrderV61(dim=dim, config=cfg)
    res = opt.optimize(oracle, x0=x0, budget=180)

    x_best = res["x_best"]
    disp = x_best - x0
    tang_disp = disp - float(np.dot(disp, n0)) * n0
    tang_norm = float(np.linalg.norm(tang_disp))
    f_drop = float(f_true(x0) - f_true(x_best))

    _frozen_assert((violations == 0), 'violations == 0', 311, (f"Expected 0 violations, got {violations}"))
    _frozen_assert((tang_norm > 0.25), 'tang_norm > 0.25', 312, (f"Boundary sliding locked! Tangential displacement too small: {tang_norm:.4f}"))
    _frozen_assert((f_drop > 0.5), 'f_drop > 0.5', 313, (f"Boundary sliding locked! Objective drop too small: {f_drop:.4f}"))

    return {
        "passed": True,
        "s0": actual_s0,
        "outward_alignment": outward_alignment,
        "queries": query_count,
        "violations": violations,
        "tangential_displacement": tang_norm,
        "f_init": float(f_true(x0)),
        "f_best": float(f_true(x_best)),
        "f_drop": f_drop,
    }


def test_3_d128_ill_conditioned_valley() -> Dict[str, object]:
    """Red-Team Test 3: d=128 ill-conditioned nonconvex valley at T=64 and T=128 vs 1D safe line search."""
    dim = 128
    tau = 0.0
    eps_f = 1e-3
    eps_g = 1e-3
    seeds = [11, 22, 33, 44, 55]

    rng_prob = np.random.default_rng(2026)
    A = rng_prob.standard_normal((dim, dim))
    Q_rot, _ = np.linalg.qr(A)

    eigs = np.geomspace(1000.0, 1.0, dim)
    x_star = np.zeros(dim, dtype=np.float64)
    z0 = np.zeros(dim, dtype=np.float64)
    z0[:4] = np.array([0.4, -0.35, 0.3, -0.25])
    z0[4:] = rng_prob.uniform(-0.15, 0.15, size=dim - 4)
    x0 = Q_rot @ z0

    def f_true(x: np.ndarray) -> float:
        z = Q_rot.T @ (x - x_star)
        quad = 0.5 * float(np.dot(eigs * z, z))
        valley = 0.0
        for i in range(4):
            valley += 5.0 * float((z[i + 1] - 0.5 * z[i] * z[i]) ** 2)
        ripple = 0.2 * float(np.sum(1.0 - np.cos(2.0 * z[:16])))
        return quad + valley + ripple

    g_fn = NonconvexL4Constraint(dim=dim, seed=909, offset=3.5)
    _frozen_assert((g_fn(x0) < tau - 0.5), 'g_fn(x0) < tau - 0.5', 357)

    f0_val = f_true(x0)
    results_by_T: Dict[str, Dict[str, object]] = {}

    for T, req_ratio in ((64, 0.90), (128, 0.85)):
        v61_residuals: List[float] = []
        base_residuals: List[float] = []
        v61_violations = 0
        base_violations = 0

        for sd in seeds:
            rng_v61 = np.random.default_rng(1000 * T + sd)

            def oracle_v61(x: np.ndarray) -> Tuple[float, float]:
                nonlocal v61_violations
                ft = f_true(x)
                gt = g_fn(x)
                if gt > tau:
                    v61_violations += 1
                _frozen_assert((gt <= tau), 'gt <= tau', 377, (f"v6.1 violation in d=128 T={T} seed={sd}: g={gt}"))
                return (
                    ft + float(rng_v61.uniform(-eps_f, eps_f)),
                    gt + float(rng_v61.uniform(-eps_g, eps_g)),
                )

            cfg = SafeZOConfig(
                tau=tau,
                tau_eps=1e-11,
                L_g=g_fn.L_g,
                M_g=g_fn.M_g,
                eps_f=eps_f,
                eps_g=eps_g,
                init_tr_radius=1.0,
                seed=sd,
            )
            opt_v61 = SafeZerothOrderV61(dim=dim, config=cfg)
            res_v61 = opt_v61.optimize(oracle_v61, x0=x0, budget=T)
            v61_residuals.append(float(f_true(res_v61["x_best"])))

            rng_base = np.random.default_rng(1000 * T + sd)

            def oracle_base(x: np.ndarray) -> Tuple[float, float]:
                nonlocal base_violations
                ft = f_true(x)
                gt = g_fn(x)
                if gt > tau:
                    base_violations += 1
                _frozen_assert((gt <= tau), 'gt <= tau', 405, (f"Baseline violation in d=128 T={T} seed={sd}: g={gt}"))
                return (
                    ft + float(rng_base.uniform(-eps_f, eps_f)),
                    gt + float(rng_base.uniform(-eps_g, eps_g)),
                )

            opt_base = SafeLineSearch1DBaseline(dim=dim, config=cfg)
            res_base = opt_base.optimize(oracle_base, x0=x0, budget=T)
            base_residuals.append(float(f_true(res_base["x_best"])))

        mean_v61 = float(np.mean(v61_residuals))
        mean_base = float(np.mean(base_residuals))
        improvement_pct = 100.0 * (mean_base - mean_v61) / max(mean_base, 1e-12)

        _frozen_assert((v61_violations == 0), 'v61_violations == 0', 419, (f"v6.1 had {v61_violations} violations at T={T}"))
        _frozen_assert((base_violations == 0), 'base_violations == 0', 420, (f"Baseline had {base_violations} violations at T={T}"))
        _frozen_assert((mean_v61 < req_ratio * mean_base), 'mean_v61 < req_ratio * mean_base', 421, (f"v6.1 did not significantly outperform 1D baseline at T={T}: "
            f"v61={mean_v61:.4f} vs base={mean_base:.4f}"))

        results_by_T[f"T={T}"] = {
            "v61_mean_residual": mean_v61,
            "baseline_1d_mean_residual": mean_base,
            "improvement_pct": improvement_pct,
            "v61_residuals": v61_residuals,
            "baseline_1d_residuals": base_residuals,
            "v61_violations": v61_violations,
            "baseline_1d_violations": base_violations,
        }

    return {
        "passed": True,
        "dim": dim,
        "condition_number": 1000.0,
        "f_init": float(f0_val),
        "comparisons": results_by_T,
    }


def main() -> None:
    t0 = time.perf_counter()

    r0 = test_0_must_fix_invariants()
    t_inv = time.perf_counter()

    r1 = test_1_adversarial_5000()
    t1 = time.perf_counter()

    r2 = test_2_boundary_sliding()
    t2 = time.perf_counter()

    r3 = test_3_d128_ill_conditioned_valley()
    t3 = time.perf_counter()

    total_time = t3 - t0
    _frozen_assert((total_time < 20.0), 'total_time < 20.0', 461, (f"Benchmark runtime {total_time:.2f}s exceeded 20s limit!"))

    summary = {
        "version": "v6.1",
        "total_runtime_sec": round(total_time, 4),
        "timings_sec": {
            "test_0_must_fix_invariants": round(t_inv - t0, 4),
            "test_1_adversarial_5000": round(t1 - t_inv, 4),
            "test_2_boundary_sliding": round(t2 - t1, 4),
            "test_3_d128_valley": round(t3 - t2, 4),
        },
        "test_0_must_fix_invariants": r0,
        "test_1_adversarial_5000": r1,
        "test_2_boundary_sliding": r2,
        "test_3_d128_valley": r3,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nALL RED-TEAM ASSERTS PASSED in {total_time:.3f}s! Results saved to {out_path}")



# === FROZEN THRESHOLD NON-ABORTING RECORDER (ADDED BY VERIFICATION AUDIT) ===
_FROZEN_V6_CHECKS = []

def _frozen_assert(cond, expr_src, line_no, msg=""):
    passed = bool(cond)
    _FROZEN_V6_CHECKS.append({
        "name": f"frozen_v6_assert_L{line_no}",
        "category": "frozen_v6_threshold",
        "threshold": expr_src,
        "actual": passed,
        "passed": passed,
        "detail": str(msg) if msg else expr_src,
    })

def _run_with_audit():
    import json as _json
    from pathlib import Path as _Path
    main()
    _res_path = _Path(__file__).resolve().parent / "results.json"
    _data = {}
    if _res_path.exists():
        try:
            _data = _json.loads(_res_path.read_text(encoding="utf-8"))
        except Exception:
            _data = {}
    import original_baseline_audit as _oba
    _audit = _oba.run_audit()
    _f_pass = sum(1 for c in _FROZEN_V6_CHECKS if c["passed"])
    _f_tot = len(_FROZEN_V6_CHECKS)
    _a_chks = _audit.get("checks", [])
    _a_pass = sum(1 for c in _a_chks if c.get("passed"))
    _a_tot = len(_a_chks)
    _align_chk = next((c for c in _a_chks if c.get("name") == "original_problem_alignment"), None)
    _aligned = bool(_align_chk["passed"]) if _align_chk is not None else None
    _data["frozen_v6_checks"] = _FROZEN_V6_CHECKS
    _data["original_baseline_audit"] = _audit
    _data["verification_summary"] = {
        "frozen_v6_passed": _f_pass,
        "frozen_v6_failed": _f_tot - _f_pass,
        "frozen_v6_total": _f_tot,
        "audit_passed": _a_pass,
        "audit_failed": _a_tot - _a_pass,
        "audit_total": _a_tot,
        "original_problem_aligned": _aligned,
        "frozen_v6_failed_names": [c["name"] for c in _FROZEN_V6_CHECKS if not c["passed"]],
        "audit_failed_names": [c["name"] for c in _a_chks if not c.get("passed")],
    }
    _res_path.write_text(_json.dumps(_data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[AUDIT] frozen_v6={_f_pass}/{_f_tot}, audit={_a_pass}/{_a_tot}, aligned={_aligned} -> {_res_path}")
# === END VERIFICATION AUDIT HELPER ===

if __name__ == "__main__":
    _run_with_audit()
