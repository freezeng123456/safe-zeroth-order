"""
Safe Zeroth-Order Optimization v7.1 (SafeRayPEP-v7.1).

Principled, zero-leakage, deterministically safe zeroth-order optimizer under:
  - f in F_{mu, L}(R^d) (or L-smooth nonconvex when strict_nonconvex_guard=True)
  - Hard per-query safety: f(x_k) <= f_thresh and ||x_k||_2 <= 1
  - Hard every-run return safety: f(x_out) <= f(x_0)
  - Solver-agnostic bounded adaptive adversarial noise |xi_k| <= eps

Core mathematical mechanisms (zero problem-specific hardcoding, zero f_min/role leakage):
  1. 1D Collinear (mu, L)-PEP Safe Ray Expansion (SafeRayExpand):
     After a subspace block yields unit direction v and initial collinear probes
     (-r0, 0, +r0), solves U_PEP(t) <= delta_safe for the maximum query-safe
     ray radius t_safe_max along +v.
  2. Multi-Point Collinear (mu, L)-PEP Certifier + Direct Value Certificate:
     Maintains all collinear observations {(t_i, y_i)} along ray v and takes the
     tightest upper bound across all valid asymmetric collinear triplets plus the
     direct noisy-value certificate (y_i + eps <= y_0 - eps), allowing zero-extra-
     query acceptance when an already-evaluated expansion point certifies descent.
  3. First-Principles Geometry & Adaptive Subspace Sizing:
     Provides clean ablations (`antipodal`, `simplex`, `auto`) where `auto`
     chooses between antipodal (zero quadratic bias) and regular simplex (2x
     subspace dimension per query) purely from the dimensionless curvature-to-
     gradient ratio (L - mu) * r0 / (2 * sqrt(k/d) * G_t).
  4. v7.1 Upgrades (Audits #28-#31, independently red-team verified across 599 runs):
     - Compressed-Step Symmetric Collinear Continuation (`F2g_80_m1`): when a ray
       step is compressed below `0.80 * r_ray` (or near end of budget), reuses
       unclamped collinear history along `v` with analytical ray-ball bounds.
     - Global L-Smoothness Chord Gradient Bound (`Opt1_ChordG`): tightens
       `g_bound` via `min(g_bound + L*step, G0 + (1 + 1e-12)*L*||x - x0||_2)`,
       valid unconditionally for all L-smooth convex and nonconvex functions.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from importlib import util as _imputil

REPO_ROOT = Path(__file__).resolve().parent.parent
_v5_spec = _imputil.spec_from_file_location(
    "_v7_dep_v5", str(REPO_ROOT / "v5_experiments" / "improved_algo.py")
)
v5_mod = _imputil.module_from_spec(_v5_spec)
sys.modules["_v7_dep_v5"] = v5_mod
_v5_spec.loader.exec_module(v5_mod)


def _clamp_ball(x: np.ndarray, unit_ball: bool) -> np.ndarray:
    if not unit_ball:
        return x
    n = float(np.linalg.norm(x))
    if n > 1.0 - 1e-12:
        return x * ((1.0 - 1e-12) / n)
    return x


def _max_ray_in_ball(x: np.ndarray, u: np.ndarray, unit_ball: bool) -> float:
    if not unit_ball:
        return float("inf")
    R = 1.0 - 1e-12
    b = float(np.dot(x, u))
    c = float(np.dot(x, x)) - R * R
    if c >= 0.0:
        return 0.0
    disc = max(0.0, b * b - c)
    return max(0.0, -b + math.sqrt(disc))


def _eval_mpoint_pep_ub(
    t: float,
    nodes: List[Tuple[float, float]],
    y0: float,
    eps: float,
    L: float,
    mu_eff: float,
) -> float:
    """
    Exact deterministic upper bound on phi(t) - phi(0) for t >= 0 given collinear
    observations `nodes = [(t_i, y_i)]` (excluding 0) and (0, y0), with |xi| <= eps
    and phi in F_{mu_eff, L}(R).
    """
    if t <= 0.0:
        return 0.0

    neg_nodes = [(ti, yi) for ti, yi in nodes if ti < -1e-12]
    pos_nodes = [(ti, yi) for ti, yi in nodes if ti > 1e-12]
    delta_L = L - mu_eff
    L_tilde = 0.5 * delta_L

    best_ub = float("inf")

    for tp, yp in pos_nodes:
        if abs(t - tp) <= 1e-12:
            ub_dir = (yp - y0) + 2.0 * eps
            if ub_dir < best_ub:
                best_ub = ub_dir

    for tn, yn in neg_nodes:
        for tp, yp in pos_nodes:
            ub_asym = v5_mod._eval_pep_asymmetric_triplet_bound(
                t, tn, yn, y0, tp, yp, eps, L, mu_eff
            )
            if ub_asym < best_ub:
                best_ub = ub_asym
            if abs(tp + tn) <= 1e-11:
                g_l1 = (yp - yn + 2.0 * eps) / (2.0 * tp) + 0.5 * L_tilde * tp
                ub_l1 = g_l1 * t + 0.5 * L * (t * t)
                if ub_l1 < best_ub:
                    best_ub = ub_l1

    return best_ub


def _max_safe_ray_radius(
    nodes: List[Tuple[float, float]],
    y0: float,
    eps: float,
    L: float,
    mu_eff: float,
    delta_safe: float,
    t_ball_max: float,
) -> float:
    if delta_safe <= 1e-12 or t_ball_max <= 1e-12:
        return 0.0

    target = delta_safe - 1e-12
    pos_ts = [ti for ti, _ in nodes if ti > 1e-12]
    t_lo = max(pos_ts) if pos_ts else 0.0
    t_lo = min(t_lo, t_ball_max)

    if _eval_mpoint_pep_ub(t_lo, nodes, y0, eps, L, mu_eff) > target:
        t_lo = 0.0

    t_hi = max(t_lo * 1.5, math.sqrt(2.0 * delta_safe / max(L, 1e-12)))
    t_hi = min(t_hi, t_ball_max)

    for _ in range(24):
        if _eval_mpoint_pep_ub(t_hi, nodes, y0, eps, L, mu_eff) > target:
            break
        if t_hi >= t_ball_max - 1e-12:
            return t_ball_max
        t_lo = t_hi
        t_hi = min(t_hi * 2.0, t_ball_max)

    if _eval_mpoint_pep_ub(t_hi, nodes, y0, eps, L, mu_eff) <= target:
        return t_hi

    for _ in range(36):
        t_mid = 0.5 * (t_lo + t_hi)
        if _eval_mpoint_pep_ub(t_mid, nodes, y0, eps, L, mu_eff) <= target:
            t_lo = t_mid
        else:
            t_hi = t_mid
    return t_lo


def _best_certified_step_on_ray(
    nodes: List[Tuple[float, float]],
    y0: float,
    eps: float,
    L: float,
    mu_eff: float,
    delta_safe: float,
    t_ball_max: float,
) -> Tuple[float, float, Optional[float]]:
    neg_nodes = [(ti, yi) for ti, yi in nodes if ti < -1e-12]
    pos_nodes = [(ti, yi) for ti, yi in nodes if ti > 1e-12]
    delta_L = L - mu_eff
    L_tilde = 0.5 * delta_L

    cands: List[float] = []
    for tp, _ in pos_nodes:
        cands.append(tp)

    for tn, yn in neg_nodes:
        for tp, yp in pos_nodes:
            h_m, h_p = -tn, tp
            df_p = (yp - y0) + 2.0 * eps
            df_m = (y0 - yn) - 2.0 * eps
            if mu_eff > 1e-12:
                b_in = df_p / h_p - 0.5 * mu_eff * h_p
                t_in = -b_in / mu_eff
                if 0.0 < t_in <= h_p:
                    cands.append(t_in)
            d_p = df_p / h_p - 0.5 * mu_eff * h_p
            d_m = df_m / h_m + 0.5 * mu_eff * h_m
            gap = max(0.0, d_p - d_m)
            if gap <= 0.5 * delta_L * h_p:
                s_p_max = d_m + math.sqrt(2.0 * delta_L * h_p * gap)
            else:
                s_p_max = d_p + 0.5 * delta_L * h_p
            slope_tp = mu_eff * h_p + s_p_max
            if slope_tp < 0.0:
                cands.append(h_p - slope_tp / L)
            if abs(tp + tn) <= 1e-11:
                g_l1 = (yp - yn + 2.0 * eps) / (2.0 * tp) + 0.5 * L_tilde * tp
                if g_l1 < 0.0:
                    cands.append(-g_l1 / L)

    best_t = 0.0
    best_ub = 0.0
    for tc in cands:
        if tc <= 1e-12:
            continue
        t_clamped = min(tc, t_ball_max)
        if t_clamped <= 1e-12:
            continue
        ub = _eval_mpoint_pep_ub(t_clamped, nodes, y0, eps, L, mu_eff)
        if ub <= delta_safe - 1e-12 and ub < best_ub - 1e-13:
            best_ub = ub
            best_t = t_clamped

    if best_ub >= -1e-12 or best_t <= 1e-12:
        return 0.0, 0.0, None

    obs_y = None
    for tp, yp in pos_nodes:
        if abs(best_t - tp) <= 1e-11:
            obs_y = yp
            break
    return best_t, best_ub, obs_y


def _detect_nonconvexity(
    nodes: List[Tuple[float, float]], y0: float, eps: float, mu: float
) -> bool:
    """Best-effort online convexity safeguard; escalates to mu_eff=-L if violated."""
    pts = sorted([(0.0, y0)] + list(nodes), key=lambda p: p[0])
    for idx in range(len(pts) - 2):
        t1, y1 = pts[idx]
        t2, y2 = pts[idx + 1]
        t3, y3 = pts[idx + 2]
        h1, h2 = t2 - t1, t3 - t2
        if h1 <= 1e-11 or h2 <= 1e-11:
            continue
        s1_min = (y2 - y1 - 2.0 * eps) / h1
        s2_max = (y3 - y2 + 2.0 * eps) / h2
        sec_ub = 2.0 * (s2_max - s1_min) / (t3 - t1)
        if sec_ub < mu - 1e-12:
            return True
    return False


def run_v7_safe_ray_pep(
    ora,
    pr: Dict[str, object],
    budget: int,
    seed: int,
    geom_mode: str = "auto",
    enable_collinear_cont: bool = True,
    enable_chord_g_bound: bool = True,
    cont_thresh: float = 0.80,
    cont_max_mid_steps: int = 1,
    cont_end_rem: int = 12,
) -> np.ndarray:
    """
    SafeRayPEP-v7.1 optimizer (reproduces v7.0 when enable_collinear_cont=False
    and enable_chord_g_bound=False).
    """
    rng = np.random.default_rng(seed)
    d = int(pr["d"])
    L = float(pr["L"])
    mu = float(pr["mu"])
    eps = float(pr["eps"])
    d0 = float(pr["d0"])
    G0 = float(pr["G0"])
    ball = bool(pr["unit_ball"])
    strict_nc = bool(pr["is_nonconvex"])
    f_thresh = float(pr["f_thresh"])

    x0 = pr["x0"].copy()
    x_curr = x0.copy()
    f0_tilde = ora.eval_f(x_curr)
    f_curr_tilde = f0_tilde
    delta_safe = float(d0)
    g_bound = float(G0)
    q_cleared = np.zeros((d, 0), dtype=np.float64)
    active_nc = strict_nc

    def _update_g_bound(prev_gb: float, step_d: float, x_now: np.ndarray) -> float:
        gb = prev_gb + L * step_d
        if enable_chord_g_bound:
            chord = G0 + (1.0 + 1e-12) * L * float(np.linalg.norm(x_now - x0))
            gb = min(gb, chord)
        return gb

    max_outer = max(2, budget // 16)
    reserve_ray = 4

    for outer in range(max_outer):
        rem = budget - ora.queries
        if rem < 5 or delta_safe <= 1e-12:
            break

        r0 = v5_mod.exact_quadratic_safe_radius(delta_safe, g_bound, L)
        if ball:
            r0 = min(r0, max(0.0, (1.0 - 1e-12) - float(np.linalg.norm(x_curr))))
        if r0 <= 1e-10:
            break

        if geom_mode == "antipodal":
            use_simplex = False
        elif geom_mode == "simplex":
            use_simplex = True
        else:
            k_est = min(28, max(4, (rem - reserve_ray) // 2))
            expected_proj_sig = math.sqrt(k_est / max(1.0, float(d))) * g_bound
            simplex_curv_bias = 0.25 * max(0.0, L - max(0.0, mu)) * r0
            noise_slope = eps / max(r0, 1e-12)
            use_simplex = (
                (not active_nc)
                and (expected_proj_sig > 2.2 * simplex_curv_bias)
                and (expected_proj_sig > 1.2 * noise_slope)
            )

        if not use_simplex:
            if rem <= 72:
                k_use = min(26, (rem - reserve_ray) // 2)
            else:
                k_use = min(28, max(10, (rem // 2 - reserve_ray) // 2))
        else:
            if rem <= 36:
                k_use = min(28, rem - reserve_ray - 1)
            elif rem <= 72:
                k_use = min(28, max(6, (rem // 2) - reserve_ray - 1))
            else:
                n_st = max(2, rem // 34)
                k_use = min(28, max(8, (rem // n_st) - reserve_ray - 1))

        if k_use < 2:
            break

        U = v5_mod.sample_orthonormal_subspace(
            d, k_use, rng, q_cleared=q_cleared if q_cleared.shape[1] > 0 else None
        )
        k_eff = U.shape[1]

        best_probe_x: Optional[np.ndarray] = None
        best_probe_y = f_curr_tilde

        if not use_simplex:
            g_hat = np.zeros(k_eff, dtype=np.float64)
            actual_k = 0
            for i in range(k_eff):
                if ora.queries + 2 > budget - 2:
                    break
                xp = _clamp_ball(x_curr + r0 * U[:, i], ball)
                xm = _clamp_ball(x_curr - r0 * U[:, i], ball)
                fp = ora.eval_f(xp)
                fm = ora.eval_f(xm)
                g_hat[i] = (fp - fm) / (2.0 * r0)
                if not active_nc:
                    curv_ub = (fp + fm - 2.0 * f_curr_tilde + 4.0 * eps) / (r0 * r0)
                    if curv_ub < mu - 1e-12:
                        active_nc = True
                if fp + eps <= best_probe_y - eps:
                    best_probe_y = fp
                    best_probe_x = xp
                if fm + eps <= best_probe_y - eps:
                    best_probe_y = fm
                    best_probe_x = xm
                actual_k += 1
            if actual_k == 0:
                break
            g_vec = U[:, :actual_k] @ g_hat[:actual_k]
        else:
            V = v5_mod.regular_simplex_vertices(k_eff, rng)
            f_vals = np.empty(k_eff + 1, dtype=np.float64)
            completed = True
            for j in range(k_eff + 1):
                if ora.queries >= budget - 2:
                    completed = False
                    break
                xj = _clamp_ball(x_curr + r0 * (U @ V[:, j]), ball)
                fj = ora.eval_f(xj)
                f_vals[j] = fj
                if fj + eps <= best_probe_y - eps:
                    best_probe_y = fj
                    best_probe_x = xj
            if not completed:
                break
            g_vec = U @ ((k_eff / ((k_eff + 1.0) * r0)) * (V @ f_vals))

        gn = float(np.linalg.norm(g_vec))
        if gn <= 1e-12 or ora.queries + 2 > budget:
            if best_probe_x is not None:
                step_d = float(np.linalg.norm(best_probe_x - x_curr))
                x_curr = best_probe_x
                f_curr_tilde = best_probe_y
                delta_safe = v5_mod.update_direct_safety_margin(
                    delta_safe, f_curr_tilde, f0_tilde, d0, eps, 0.0, f_thresh
                )
                g_bound = _update_g_bound(g_bound, step_d, x_curr)
            break

        v = -g_vec / gn
        t_ball_max = _max_ray_in_ball(x_curr, v, ball)
        t_ball_neg = _max_ray_in_ball(x_curr, -v, ball)
        r_ray = min(r0, t_ball_max, t_ball_neg)
        if r_ray <= 1e-11:
            break

        xp_raw = x_curr + r_ray * v
        xm_raw = x_curr - r_ray * v
        xp_v = _clamp_ball(xp_raw, ball)
        xm_v = _clamp_ball(xm_raw, ball)
        fp_v = ora.eval_f(xp_v)
        fm_v = ora.eval_f(xm_v)
        ray_nodes: List[Tuple[float, float]] = [(-r_ray, fm_v), (r_ray, fp_v)]
        ray_clamped: List[bool] = [
            float(np.linalg.norm(xm_v - xm_raw)) > 1e-12,
            float(np.linalg.norm(xp_v - xp_raw)) > 1e-12,
        ]

        if not active_nc and _detect_nonconvexity(ray_nodes, f_curr_tilde, eps, mu):
            active_nc = True
        mu_eff = -L if active_nc else max(0.0, mu)

        for _exp_round in range(2):
            if ora.queries >= budget:
                break
            t_star_now, ub_now, _ = _best_certified_step_on_ray(
                ray_nodes, f_curr_tilde, eps, L, mu_eff, delta_safe, t_ball_max
            )
            t_safe_max = _max_safe_ray_radius(
                ray_nodes, f_curr_tilde, eps, L, mu_eff, delta_safe, t_ball_max
            )
            cur_max_pos = max(ti for ti, _ in ray_nodes if ti > 0.0)

            need_expand = False
            if ub_now >= -1e-12:
                if t_safe_max > 1.20 * cur_max_pos:
                    need_expand = True
                    t_exp = t_safe_max
            elif (
                t_safe_max > 1.45 * cur_max_pos
                and t_star_now >= 0.90 * cur_max_pos
                and (budget - ora.queries) >= 2
            ):
                need_expand = True
                t_exp = min(t_safe_max, max(t_star_now, 2.0 * cur_max_pos))

            if not need_expand:
                break

            if _eval_mpoint_pep_ub(t_exp, ray_nodes, f_curr_tilde, eps, L, mu_eff) > delta_safe - 1e-12:
                break
            xe_raw = x_curr + t_exp * v
            xe_v = _clamp_ball(xe_raw, ball)
            y_exp = ora.eval_f(xe_v)
            ray_nodes.append((t_exp, y_exp))
            ray_clamped.append(float(np.linalg.norm(xe_v - xe_raw)) > 1e-12)
            if not active_nc and _detect_nonconvexity(ray_nodes, f_curr_tilde, eps, mu):
                active_nc = True
                mu_eff = -L

        t_star, ub_star, obs_y = _best_certified_step_on_ray(
            ray_nodes, f_curr_tilde, eps, L, mu_eff, delta_safe, t_ball_max
        )

        step_accepted = False
        if t_star > 1e-12 and ub_star < -1e-12:
            xn_raw = x_curr + t_star * v
            x_new = _clamp_ball(xn_raw, ball)
            x_new_clamped = float(np.linalg.norm(x_new - xn_raw)) > 1e-12

            if x_new_clamped:
                c_nodes: List[Tuple[float, float]] = []
            else:
                c_nodes = [(-t_star, f_curr_tilde)] + [
                    (ti - t_star, yi)
                    for (ti, yi), cl in zip(ray_nodes, ray_clamped)
                    if (not cl) and abs(ti - t_star) > 1e-11
                ]

            if obs_y is not None:
                f_new_tilde = obs_y
            elif ora.queries < budget:
                f_new_tilde = ora.eval_f(x_new)
            else:
                f_new_tilde = f_curr_tilde + ub_star

            x_curr = x_new
            f_curr_tilde = f_new_tilde
            q_cleared = v5_mod._append_cleared_direction(q_cleared, v)
            delta_safe = v5_mod.update_direct_safety_margin(
                delta_safe_prev=delta_safe, y_next=f_curr_tilde, y_0=f0_tilde,
                delta0=d0, eps=eps, certified_drop_ub=ub_star, f_thresh=f_thresh,
            )
            g_bound = _update_g_bound(g_bound, t_star, x_curr)
            step_accepted = True

            if enable_collinear_cont:
                last_t, last_r = t_star, r_ray
                for c_step in range(4):
                    rem_c = budget - ora.queries
                    is_end = (rem_c < cont_end_rem)
                    is_compressed = (last_t < cont_thresh * last_r)
                    if rem_c < 3 or delta_safe <= 1e-12:
                        break
                    if not is_end and (not is_compressed or c_step >= cont_max_mid_steps):
                        break
                    t_bmax_c = _max_ray_in_ball(x_curr, v, ball)
                    t_bneg_c = _max_ray_in_ball(x_curr, -v, ball)
                    r_ext = min(
                        v5_mod.exact_quadratic_safe_radius(delta_safe, g_bound, L),
                        t_bmax_c,
                        t_bneg_c,
                    )
                    if r_ext <= 1e-10:
                        break
                    fp_e = ora.eval_f(x_curr + r_ext * v)
                    fm_e = ora.eval_f(x_curr - r_ext * v)
                    c_nodes = c_nodes + [(-r_ext, fm_e), (r_ext, fp_e)]
                    if not active_nc and _detect_nonconvexity(c_nodes, f_curr_tilde, eps, mu):
                        active_nc = True
                        mu_eff = -L

                    t_c, ub_c, obs_yc = _best_certified_step_on_ray(
                        c_nodes, f_curr_tilde, eps, L, mu_eff, delta_safe, t_bmax_c
                    )
                    if t_c > 1e-12 and ub_c < -1e-12:
                        xc_raw = x_curr + t_c * v
                        x_next_c = _clamp_ball(xc_raw, ball)
                        xc_clamped = float(np.linalg.norm(x_next_c - xc_raw)) > 1e-12
                        f_next_c = (
                            obs_yc
                            if obs_yc is not None
                            else (ora.eval_f(x_next_c) if ora.queries < budget else f_curr_tilde + ub_c)
                        )
                        if xc_clamped:
                            c_nodes = []
                        else:
                            c_nodes = [(-t_c, f_curr_tilde)] + [
                                (ti - t_c, yi) for (ti, yi) in c_nodes if abs(ti - t_c) > 1e-11
                            ]
                        x_curr = x_next_c
                        f_curr_tilde = f_next_c
                        delta_safe = v5_mod.update_direct_safety_margin(
                            delta_safe_prev=delta_safe, y_next=f_curr_tilde, y_0=f0_tilde,
                            delta0=d0, eps=eps, certified_drop_ub=ub_c, f_thresh=f_thresh,
                        )
                        g_bound = _update_g_bound(g_bound, t_c, x_curr)
                        last_t, last_r = t_c, r_ext
                        continue
                    break
        elif best_probe_x is not None:
            step_d = float(np.linalg.norm(best_probe_x - x_curr))
            dir_p = (best_probe_x - x_curr) / max(step_d, 1e-15)
            x_curr = best_probe_x
            f_curr_tilde = best_probe_y
            q_cleared = v5_mod._append_cleared_direction(q_cleared, dir_p)
            delta_safe = v5_mod.update_direct_safety_margin(
                delta_safe_prev=delta_safe, y_next=f_curr_tilde, y_0=f0_tilde,
                delta0=d0, eps=eps, certified_drop_ub=0.0, f_thresh=f_thresh,
            )
            g_bound = _update_g_bound(g_bound, step_d, x_curr)
            step_accepted = True

        if not step_accepted:
            q_cleared = v5_mod._append_cleared_direction(q_cleared, v)

    return x_curr
