"""
Head-to-head evaluation of SafeRayPEP-v7.0 (antipodal / simplex / auto ablations)
against the frozen Solid Baseline Suite (`benchmarks/solid_baseline_suite.py`).

Uses the EXACT same ZeroLeakageOracle, problem seeds, budgets, and hard zero-violation gates.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
sys.path.insert(0, str(REPO_ROOT / "v7_experiments"))

import solid_baseline_suite as sbs  # noqa: E402
import algo_v7  # noqa: E402


V7_SOLVERS = {
    "v7_Antipodal": lambda ora, pr, b, s: algo_v7.run_v7_safe_ray_pep(ora, pr, b, s, geom_mode="antipodal"),
    "v7_Simplex": lambda ora, pr, b, s: algo_v7.run_v7_safe_ray_pep(ora, pr, b, s, geom_mode="simplex"),
    "v7_Auto": lambda ora, pr, b, s: algo_v7.run_v7_safe_ray_pep(ora, pr, b, s, geom_mode="auto"),
}


def eval_v7_cell(
    family: str,
    d: int,
    mu: float,
    L: float,
    c_or_eps: float,
    is_c: bool,
    budget: int,
    unit_ball: bool,
    r_star: float,
    delta0_override,
    policy: str,
    n_seeds: int,
    seed_base: int,
):
    eps = (c_or_eps / np.sqrt(d)) if is_c else c_or_eps
    out = {}
    for sname, sfn in V7_SOLVERS.items():
        t0 = time.perf_counter()
        fracs, descs, stalls = [], [], 0
        q_viols = b_viols = r_viols = bud_viols = any_viols = 0
        qs = []
        for k in range(n_seeds):
            sd = seed_base + k
            pr = sbs.make_suite_problem(
                family=family, d=d, mu=mu, L=L, eps=float(eps), seed=sd,
                unit_ball=unit_ball, r_star=r_star, delta0_override=delta0_override,
            )
            ora = sbs.ZeroLeakageOracle(
                f_func=pr["f"], x0=pr["x0"], f_thresh=pr["f_thresh"],
                eps=float(eps), budget=budget, unit_ball=unit_ball, policy=policy, seed=sd + 9999,
            )
            x_out = sfn(ora, pr, budget, sd + 50000)
            aud = ora.audit_return(x_out, pr["f_min"])
            fracs.append(aud["frac_gain"])
            descs.append(aud["abs_descent"])
            stalls += int(aud["stalled"])
            q_viols += aud["query_violations"]
            b_viols += aud["ball_violations"]
            r_viols += aud["return_violations"]
            bud_viols += aud["budget_violations"]
            any_viols += aud["any_violation"]
            qs.append(aud["queries"])
        elapsed_ms = 1000.0 * (time.perf_counter() - t0) / max(1, n_seeds)
        out[sname] = {
            "n_seeds": n_seeds,
            "mean_frac_gain_pct": round(100.0 * float(np.mean(fracs)), 3),
            "p10_frac_gain_pct": round(100.0 * float(np.percentile(fracs, 10)), 3),
            "mean_abs_desc": round(float(np.mean(descs)), 5),
            "stall_pct": round(100.0 * stalls / n_seeds, 1),
            "mean_queries": round(float(np.mean(qs)), 1),
            "violations_total": int(q_viols + b_viols + r_viols + bud_viols),
            "q_viol": int(q_viols),
            "ball_viol": int(b_viols),
            "ret_viol": int(r_viols),
            "bud_viol": int(bud_viols),
            "any_viol_runs": int(any_viols),
            "ms_per_run": round(elapsed_ms, 2),
        }
    return out


def main() -> None:
    t_all = time.perf_counter()
    base_data = json.load(open(REPO_ROOT / "benchmarks" / "solid_baseline_results.json"))
    base_res = base_data["results"]

    v7_res = {"suite_1a_small_gap_d128": {}, "suite_1b_macro_sweep": {}, "suite_2_redteam": {}, "suite_3_valley": {}}

    # Suite 1A
    for fam in ("quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4", "nonquad_hinge"):
        v7_res["suite_1a_small_gap_d128"][fam] = {}
        for pol in ("O1_anti_descent", "O2_unsafe_return_trap", "O3_pep_curvature", "O4_iid_rademacher"):
            v7_res["suite_1a_small_gap_d128"][fam][pol] = eval_v7_cell(
                fam, 128, 1.0, 4.0, 0.02, True, 65, True, 0.20, 0.02592, pol, 15, 1000
            )

    # Suite 1B
    sweep_specs = [
        ("d32_c0.05", 32, 0.05),
        ("d32_c0.20", 32, 0.20),
        ("d64_c0.05", 64, 0.05),
        ("d64_c0.20", 64, 0.20),
        ("d128_c0.02", 128, 0.02),
        ("d128_c0.20", 128, 0.20),
    ]
    for tag, d, c_val in sweep_specs:
        v7_res["suite_1b_macro_sweep"][tag] = {}
        for fam in ("quad_geom", "nonquad_logcosh", "nonquad_hinge"):
            v7_res["suite_1b_macro_sweep"][tag][fam] = {}
            for pol in ("O1_anti_descent", "O2_unsafe_return_trap"):
                v7_res["suite_1b_macro_sweep"][tag][fam][pol] = eval_v7_cell(
                    fam, d, 1.0, 4.0, c_val, True, 1 + d // 2, True, 0.65, None, pol, 12, 2000
                )

    # Suite 2
    v7_res["suite_2_redteam"]["opt_start_d64_c0.05_trap"] = eval_v7_cell(
        "opt_start", 64, 1.0, 4.0, 0.05, True, 33, True, 0.0, 0.02592, "O2_unsafe_return_trap", 20, 3000
    )
    v7_res["suite_2_redteam"]["nonconvex_L4_d64_c0.02_anti"] = eval_v7_cell(
        "nonconvex_L4", 64, -4.0, 4.0, 0.02, True, 33, True, 0.0, 0.02592, "O1_anti_descent", 20, 3100
    )

    # Suite 3
    for T in (64, 128):
        v7_res["suite_3_valley"][f"valley_d128_k1000_T{T}"] = eval_v7_cell(
            "quad_geom", 128, 0.01, 10.0, 1e-4, False, T, False, 0.8, None, "O1_anti_descent", 10, 4000
        )

    # Global safety audit
    g_audit = {s: {"total_runs": 0, "viol_runs": 0, "q": 0, "ball": 0, "ret": 0, "bud": 0} for s in V7_SOLVERS}

    def _walk(node):
        if isinstance(node, dict):
            if "v7_Auto" in node:
                for s, st in node.items():
                    g = g_audit[s]
                    g["total_runs"] += st["n_seeds"]
                    g["viol_runs"] += st["any_viol_runs"]
                    g["q"] += st["q_viol"]
                    g["ball"] += st["ball_viol"]
                    g["ret"] += st["ret_viol"]
                    g["bud"] += st["bud_viol"]
            else:
                for v in node.values():
                    _walk(v)

    _walk(v7_res)
    elapsed = round(time.perf_counter() - t_all, 3)

    out_path = Path(__file__).resolve().parent / "v7_eval_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"elapsed_s": elapsed, "global_safety_audit": g_audit, "results": v7_res}, f, indent=2)

    print(f"=== V7.0 EVALUATION COMPLETED in {elapsed}s ===")
    for s, g in g_audit.items():
        print(f"  {s:14s}: {g['total_runs']} runs | viol_runs={g['viol_runs']} (q={g['q']}, ball={g['ball']}, ret={g['ret']}, bud={g['bud']})")

    print("\n--- Suite 1A (d=128, Q=65, c=0.02, small_gap, O1_anti_descent): v7 vs Best Solid Baselines (B0, B4a, B4b) ---")
    for fam in ("quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4", "nonquad_hinge"):
        b = base_res["suite_1a_small_gap_d128"][fam]["O1_anti_descent"]
        v = v7_res["suite_1a_small_gap_d128"][fam]["O1_anti_descent"]
        print(
            f"  {fam:14s} | B0:{b['B0_FixedBatch']['mean_frac_gain_pct']:5.2f}% | "
            f"B4a:{b['B4a_v51_Adapt']['mean_frac_gain_pct']:5.2f}%({b['B4a_v51_Adapt']['stall_pct']:3.0f}%) | "
            f"B4b:{b['B4b_v51_Simp']['mean_frac_gain_pct']:5.2f}%({b['B4b_v51_Simp']['stall_pct']:3.0f}%) || "
            f"v7_Anti:{v['v7_Antipodal']['mean_frac_gain_pct']:5.2f}%({v['v7_Antipodal']['stall_pct']:3.0f}%) | "
            f"v7_Simp:{v['v7_Simplex']['mean_frac_gain_pct']:5.2f}%({v['v7_Simplex']['stall_pct']:3.0f}%) | "
            f"v7_Auto:{v['v7_Auto']['mean_frac_gain_pct']:5.2f}%({v['v7_Auto']['stall_pct']:3.0f}%)"
        )

    print("\n--- Suite 1A across ALL 4 Oracles (5-family mean) ---")
    for pol in ("O1_anti_descent", "O2_unsafe_return_trap", "O3_pep_curvature", "O4_iid_rademacher"):
        b4a = np.mean([base_res["suite_1a_small_gap_d128"][f][pol]["B4a_v51_Adapt"]["mean_frac_gain_pct"] for f in ("quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4", "nonquad_hinge")])
        b4b = np.mean([base_res["suite_1a_small_gap_d128"][f][pol]["B4b_v51_Simp"]["mean_frac_gain_pct"] for f in ("quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4", "nonquad_hinge")])
        v_an = np.mean([v7_res["suite_1a_small_gap_d128"][f][pol]["v7_Antipodal"]["mean_frac_gain_pct"] for f in ("quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4", "nonquad_hinge")])
        v_si = np.mean([v7_res["suite_1a_small_gap_d128"][f][pol]["v7_Simplex"]["mean_frac_gain_pct"] for f in ("quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4", "nonquad_hinge")])
        v_au = np.mean([v7_res["suite_1a_small_gap_d128"][f][pol]["v7_Auto"]["mean_frac_gain_pct"] for f in ("quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4", "nonquad_hinge")])
        print(f"  {pol:22s} | B4a:{b4a:5.2f}% | B4b:{b4b:5.2f}% || v7_Anti:{v_an:5.2f}% | v7_Simp:{v_si:5.2f}% | v7_Auto:{v_au:5.2f}%")

    print("\n--- Suite 1B (Macro-Gap Sweep, O1_anti_descent, quad_geom) ---")
    for tag, _, _ in sweep_specs:
        b = base_res["suite_1b_macro_sweep"][tag]["quad_geom"]["O1_anti_descent"]
        v = v7_res["suite_1b_macro_sweep"][tag]["quad_geom"]["O1_anti_descent"]
        print(
            f"  {tag:10s} | B4a:{b['B4a_v51_Adapt']['mean_frac_gain_pct']:5.2f}%({b['B4a_v51_Adapt']['stall_pct']:3.0f}%) | "
            f"B4b:{b['B4b_v51_Simp']['mean_frac_gain_pct']:5.2f}%({b['B4b_v51_Simp']['stall_pct']:3.0f}%) || "
            f"v7_Anti:{v['v7_Antipodal']['mean_frac_gain_pct']:5.2f}%({v['v7_Antipodal']['stall_pct']:3.0f}%) | "
            f"v7_Simp:{v['v7_Simplex']['mean_frac_gain_pct']:5.2f}%({v['v7_Simplex']['stall_pct']:3.0f}%) | "
            f"v7_Auto:{v['v7_Auto']['mean_frac_gain_pct']:5.2f}%({v['v7_Auto']['stall_pct']:3.0f}%)"
        )

    print("\n--- Suite 1B (Macro-Gap Sweep, O1_anti_descent, nonquad_hinge) ---")
    for tag, _, _ in sweep_specs:
        b = base_res["suite_1b_macro_sweep"][tag]["nonquad_hinge"]["O1_anti_descent"]
        v = v7_res["suite_1b_macro_sweep"][tag]["nonquad_hinge"]["O1_anti_descent"]
        print(
            f"  {tag:10s} | B4a:{b['B4a_v51_Adapt']['mean_frac_gain_pct']:5.2f}%({b['B4a_v51_Adapt']['stall_pct']:3.0f}%) | "
            f"B4b:{b['B4b_v51_Simp']['mean_frac_gain_pct']:5.2f}%({b['B4b_v51_Simp']['stall_pct']:3.0f}%) || "
            f"v7_Anti:{v['v7_Antipodal']['mean_frac_gain_pct']:5.2f}%({v['v7_Antipodal']['stall_pct']:3.0f}%) | "
            f"v7_Simp:{v['v7_Simplex']['mean_frac_gain_pct']:5.2f}%({v['v7_Simplex']['stall_pct']:3.0f}%) | "
            f"v7_Auto:{v['v7_Auto']['mean_frac_gain_pct']:5.2f}%({v['v7_Auto']['stall_pct']:3.0f}%)"
        )

    print("\n--- Suite 3: Ill-Conditioned Valley (d=128, kappa=1000, O1_anti_descent) ---")
    for T in (64, 128):
        b = base_res["suite_3_valley"][f"valley_d128_k1000_T{T}"]
        v = v7_res["suite_3_valley"][f"valley_d128_k1000_T{T}"]
        print(
            f"  T={T:<3d} | B4b:{b['B4b_v51_Simp']['mean_frac_gain_pct']:5.2f}% | "
            f"B5:{b['B5_v61_Clean']['mean_frac_gain_pct']:5.2f}% || "
            f"v7_Anti:{v['v7_Antipodal']['mean_frac_gain_pct']:5.2f}% | "
            f"v7_Simp:{v['v7_Simplex']['mean_frac_gain_pct']:5.2f}% | "
            f"v7_Auto:{v['v7_Auto']['mean_frac_gain_pct']:5.2f}%"
        )


if __name__ == "__main__":
    main()
