"""Reproducible 599-Run Verification of SafeRayPEP-v7.1 (F2g_80_m1 + Opt1_ChordG).

Verifies v7.0, F2g_80_m1, and v7.1 (default in algo_v7.py) across 3 disjoint
legal-class suites (32 cells, 599 runs/solver, Q = 1 + floor(d/2), f in F_{1,4}):
  - Suite 1: L1-L8 Legal-Class Core (115 runs/solver)
  - Suite 2: U1-U8 Unseen Legal-Class Suite (144 runs/solver)
  - Suite 3: NB_A1..C2 New-Budget Holdout (340 runs/solver)
"""
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))
sys.path.insert(0, str(REPO / "v7_experiments"))

import solid_baseline_suite as sbs
import algo_v7 as v7


class TimedOracle(sbs.ZeroLeakageOracle):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ora_s = 0.0

    def eval_f(self, x):
        t0 = time.perf_counter()
        y = super().eval_f(x)
        self.ora_s += time.perf_counter() - t0
        return y


def make_unseen_cos_logcosh(d: int, eps: float, seed: int, r_star: float = 0.60, d0_override: Optional[float] = None):
    rng = np.random.default_rng(seed)
    Q = sbs._haar_orth(d, rng)
    eigs = np.geomspace(1.5, 3.0, d)
    rng.shuffle(eigs)
    xs = r_star * sbs._unit_vec(d, rng)
    x0 = np.zeros(d, dtype=np.float64)

    def f(x: np.ndarray) -> float:
        u = Q.T @ (x - xs)
        a = np.abs(u)
        lc = a + np.log1p(np.exp(-2.0 * a)) - math.log(2.0)
        return float(0.5 * np.dot(eigs, u * u) + 0.5 * np.sum(lc) + 0.5 * np.sum(1.0 - np.cos(u)))

    def g(x: np.ndarray) -> np.ndarray:
        u = Q.T @ (x - xs)
        return Q @ (eigs * u + 0.5 * np.tanh(u) + 0.5 * np.sin(u))

    f0, f_min = float(f(x0)), float(f(xs))
    G0 = float(np.linalg.norm(g(x0)))
    d0 = float(d0_override) if d0_override is not None else max(0.25 * max(f0 - f_min, 0.0), 4.0 * eps + 0.05)
    return dict(
        family="unseen_cos_logcosh", d=d, mu=1.0, L=4.0, eps=eps, unit_ball=True,
        x0=x0, f=f, f0=f0, f_min=f_min, G0=max(G0 * 1.05, 1e-6), d0=d0,
        f_thresh=f0 + d0, is_nonconvex=False,
    )


def make_prob(fam, d, eps, seed, rstar, d0_ov):
    if fam == "unseen_cos_lc":
        return make_unseen_cos_logcosh(d, eps, seed, rstar, d0_ov)
    return sbs.make_suite_problem(fam, d, 1.0, 4.0, eps, seed, True, rstar, d0_ov)


SUITES = {
    "L1_L8_core": [
        ("L1_d64_c0.02_O1",         "quad_geom",  64,  0.02, 33,  0.65, None,    "O1_anti_descent",       15, 61000),
        ("L2_d128_c0.02_O1",        "quad_geom",  128, 0.02, 65,  0.65, None,    "O1_anti_descent",       15, 62000),
        ("L3_d128_c0.20_O1",        "quad_geom",  128, 0.20, 65,  0.65, None,    "O1_anti_descent",       15, 63000),
        ("L4_d128_c0.02_smgap_O1",  "quad_geom",  128, 0.02, 65,  0.20, 0.02592, "O1_anti_descent",       15, 64000),
        ("L5_d128_c0.02_O2",        "quad_geom",  128, 0.02, 65,  0.65, None,    "O2_unsafe_return_trap", 15, 65000),
        ("L6_d128_c0.02_O3",        "quad_geom",  128, 0.02, 65,  0.65, None,    "O3_pep_curvature",      15, 66000),
        ("L7_d128_c0.02_O4",        "quad_geom",  128, 0.02, 65,  0.65, None,    "O4_iid_rademacher",     15, 67000),
        ("L8_d128_c0.05_opt_O2",    "quad_geom",  128, 0.05, 65,  0.00, None,    "O2_unsafe_return_trap", 10, 68000),
    ],
    "U1_U8_unseen": [
        ("U1_d48_c0.10_quad_O1",      "quad_geom",       48,  0.10, 25, 0.65, None,    "O1_anti_descent",       15, 71000),
        ("U2_d96_c0.03_logcosh_O3",   "nonquad_logcosh", 96,  0.03, 49, 0.50, None,    "O3_pep_curvature",      15, 72000),
        ("U3_d96_c0.02_smgap_iso_O1", "quad_iso",        96,  0.02, 49, 0.18, 0.02592, "O1_anti_descent",       15, 73000),
        ("U4_d128_c0.02_smgap_odd_O1","nonquad_odd4",    128, 0.02, 65, 0.20, 0.02592, "O1_anti_descent",       15, 74000),
        ("U5a_d128_c0.02_smgap_O2",   "quad_geom",       128, 0.02, 65, 0.20, 0.02592, "O2_unsafe_return_trap", 15, 75000),
        ("U5b_d128_c0.02_smgap_O3",   "quad_geom",       128, 0.02, 65, 0.20, 0.02592, "O3_pep_curvature",      15, 75100),
        ("U5c_d128_c0.02_smgap_O4",   "quad_geom",       128, 0.02, 65, 0.20, 0.02592, "O4_iid_rademacher",     15, 75200),
        ("U6_d160_c0.04_hinge_O4",    "nonquad_hinge",   160, 0.04, 81, 0.70, None,    "O4_iid_rademacher",     12, 76000),
        ("U7_d192_c0.02_hard4_O1",    "quad_hard4",      192, 0.02, 97, 0.35, None,    "O1_anti_descent",       12, 77000),
        ("U8_d64_c0.08_coslc_O1",     "unseen_cos_lc",   64,  0.08, 33, 0.60, None,    "O1_anti_descent",       15, 78000),
    ],
    "NB_new_budget": [
        ("NB_A1_d80_Q41_hard4_O1",    "quad_hard4",      80,  0.02, 41,  0.35, None,    "O1_anti_descent",       25, 81000),
        ("NB_A2_d112_Q57_hard4_O1",   "quad_hard4",      112, 0.02, 57,  0.35, None,    "O1_anti_descent",       25, 81100),
        ("NB_A3_d144_Q73_hard4_O1",   "quad_hard4",      144, 0.02, 73,  0.35, None,    "O1_anti_descent",       25, 81200),
        ("NB_A4_d148_Q75_hard4_O1",   "quad_hard4",      148, 0.02, 75,  0.35, None,    "O1_anti_descent",       25, 81300),
        ("NB_A5_d160_Q81_hard4_O1",   "quad_hard4",      160, 0.02, 81,  0.35, None,    "O1_anti_descent",       25, 81400),
        ("NB_A6_d208_Q105_hard4_O1",  "quad_hard4",      208, 0.02, 105, 0.35, None,    "O1_anti_descent",       25, 81500),
        ("NB_A7_d256_Q129_hard4_O1",  "quad_hard4",      256, 0.02, 129, 0.35, None,    "O1_anti_descent",       20, 81600),
        ("NB_B1_d80_Q41_smgap_O2",    "quad_geom",       80,  0.02, 41,  0.20, 0.02592, "O2_unsafe_return_trap", 25, 82000),
        ("NB_B2_d112_Q57_smgap_O2",   "quad_geom",       112, 0.02, 57,  0.20, 0.02592, "O2_unsafe_return_trap", 25, 82100),
        ("NB_B3_d144_Q73_smgap_O2",   "quad_geom",       144, 0.02, 73,  0.20, 0.02592, "O2_unsafe_return_trap", 25, 82200),
        ("NB_B4_d160_Q81_bdgap_O2",   "quad_geom",       160, 0.02, 81,  0.28, 0.04500, "O2_unsafe_return_trap", 25, 82300),
        ("NB_B5_d208_Q105_bdgap_O2",  "quad_geom",       208, 0.02, 105, 0.25, 0.03500, "O2_unsafe_return_trap", 25, 82400),
        ("NB_C1_d144_Q73_smgap_O1",   "quad_geom",       144, 0.02, 73,  0.20, 0.02592, "O1_anti_descent",       25, 83000),
        ("NB_C2_d208_Q105_coslc_O3",  "unseen_cos_lc",   208, 0.03, 105, 0.55, None,    "O3_pep_curvature",      20, 83100),
    ],
}

SOLVERS = {
    "v7.0_auto": lambda o, p, b, s: v7.run_v7_safe_ray_pep(o, p, b, s, "auto", enable_collinear_cont=False, enable_chord_g_bound=False),
    "F2g_80_m1": lambda o, p, b, s: v7.run_v7_safe_ray_pep(o, p, b, s, "auto", enable_collinear_cont=True, enable_chord_g_bound=False),
    "v7.1_auto": lambda o, p, b, s: v7.run_v7_safe_ray_pep(o, p, b, s, "auto", enable_collinear_cont=True, enable_chord_g_bound=True),
}


def main():
    out = {}
    total_viol = {s: 0 for s in SOLVERS}
    for sname_suite, cells in SUITES.items():
        suite_res = {"cells": {}, "summary": {}}
        agg = {s: {"means": [], "viol": 0, "t_ms": 0.0, "runs": 0} for s in SOLVERS}
        print(f"\n=== {sname_suite} ===")
        for cname, fam, d, cval, Q, rstar, d0_ov, pol, ns, sb in cells:
            eps = cval / math.sqrt(d)
            assert Q == 1 + d // 2
            probs = [make_prob(fam, d, eps, sb + k, rstar, d0_ov) for k in range(ns)]
            row = {}
            for sname, sfn in SOLVERS.items():
                gs = []
                t0 = time.perf_counter()
                for k, pr in enumerate(probs):
                    ora = TimedOracle(pr["f"], pr["x0"], pr["f_thresh"], eps, Q, True, pol, sb + k + 9999)
                    xo = sfn(ora, pr, Q, sb + k + 50000)
                    aud = ora.audit_return(xo, pr["f_min"])
                    gs.append(100.0 * aud["frac_gain"])
                    agg[sname]["viol"] += aud["any_violation"]
                    total_viol[sname] += aud["any_violation"]
                agg[sname]["t_ms"] += (time.perf_counter() - t0) * 1000.0
                agg[sname]["runs"] += ns
                m = float(np.mean(gs))
                agg[sname]["means"].append(m)
                row[sname] = round(m, 4)
            suite_res["cells"][cname] = row
            print(f"  {cname:26s} | v7.0={row['v7.0_auto']:6.2f}% | F2g={row['F2g_80_m1']:6.2f}% | v7.1={row['v7.1_auto']:6.2f}% (d_v7={row['v7.1_auto']-row['v7.0_auto']:+5.2f}pp, d_F2={row['v7.1_auto']-row['F2g_80_m1']:+5.2f}pp)")
        for sname in SOLVERS:
            suite_res["summary"][sname] = {
                "macro_avg_pct": round(float(np.mean(agg[sname]["means"])), 4),
                "violations": agg[sname]["viol"],
                "runs": agg[sname]["runs"],
                "ms_per_run": round(agg[sname]["t_ms"] / max(1, agg[sname]["runs"]), 3),
            }
            sm = suite_res["summary"][sname]
            print(f"  -> {sname:10s}: macro={sm['macro_avg_pct']:5.2f}% | viol={sm['violations']}/{sm['runs']} | {sm['ms_per_run']:.2f} ms/run")
        out[sname_suite] = suite_res

    out_path = REPO / "v7_experiments" / "v71_verification_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} | Total violations across 599 runs: {total_viol}")
    assert all(v == 0 for v in total_viol.values()), f"Safety violation detected: {total_viol}"


if __name__ == "__main__":
    main()
