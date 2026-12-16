"""
Safe Zeroth-Order Optimization v5.1 (SafeSubspaceCD-v5.1) & v4.1 Reference.

Implements all v5.1 peer-review Must-Fix upgrades over v4.1:
1. Exact full quadratic safe probe radius:
   Solves G_t * r + (L / 2) * r^2 <= Delta_{safe, t} for the exact positive root
   r_safe = (-G_t + sqrt(G_t^2 + 2 * L * Delta_{safe, t})) / L.
2. Direct threshold safety margin (zero slack loss on certified descent):
   Updates Delta_{safe, t+1} = max(Delta_{safe, t} - min(0, U_cert),
   Delta_0 - (y_{t+1} - y_0 + 2 * eps)) (and >= f_thresh - y_{t+1} - eps when
   an explicit threshold f_thresh is given), preserving a provable 0-violation
   guarantee without losing safety slack to 2*eps noise overhead.
3. Collinear-only 4-point 1D (mu, L)-PEP certificate:
   Extends 3-point 1D (mu, L)-PEP to strictly collinear 4-point configurations
   along the same unit line v (rejecting any non-collinear points), with
   strict_nonconvex_guard strictly binding mu_eff = -L and L_tilde = L plus
   online convexity-violation auto-escalation across all collinear triplets.
4. Variable-k_m tail regular simplex allocation:
   Dynamically sets k_m = min(k_max, rem - reserve - 1) on the final regular
   simplex stage so remaining query budget is fully utilized without waste.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# 1. Worst-Case Deterministic Adversarial Oracle & Safety Tracker
# =============================================================================

@dataclass
class OracleResult:
    value: float
    true_value: float
    noise: float
    is_violation: bool


class WorstCaseAdversarialOracle:
    """
    Deterministic worst-case adversarial noise oracle with strict safety tracking.

    For every query x, returns f_tilde(x) = f(x) + xi(x) with |xi(x)| <= eps.
    Hard safety condition: f(x) <= f(x0) + Delta0 (checked against exact f(x)).
    """

    def __init__(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        eps: float,
        delta0: float,
        mode: str = "adversarial_probe",
        grad_func: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        self.func = func
        self.grad_func = grad_func
        self.x0 = np.asarray(x0, dtype=np.float64).copy()
        self.f0_true = float(self.func(self.x0))
        self.eps = float(eps)
        self.delta0 = float(delta0)
        self.safety_limit = self.f0_true + self.delta0
        self.mode = mode

        self.queries: int = 0
        self.violations: int = 0
        self.max_violation_amount: float = 0.0
        self.best_true_f: float = self.f0_true
        self.best_x: np.ndarray = self.x0.copy()
        self._last_center_x: np.ndarray = self.x0.copy()
        self._last_center_f: float = self.f0_true
        self._toggle: int = 0

    def query(
        self,
        x: np.ndarray,
        role: str = "probe",
        center_x: Optional[np.ndarray] = None,
    ) -> float:
        x = np.asarray(x, dtype=np.float64)
        f_true = float(self.func(x))
        self.queries += 1

        if f_true > self.safety_limit + 1e-12:
            self.violations += 1
            self.max_violation_amount = max(
                self.max_violation_amount, f_true - self.safety_limit
            )

        if f_true < self.best_true_f:
            self.best_true_f = f_true
            self.best_x = x.copy()

        if role == "center":
            self._last_center_x = x.copy()
            self._last_center_f = f_true

        xi = self._choose_adversarial_noise(x, f_true, role, center_x)
        return f_true + xi

    def _choose_adversarial_noise(
        self,
        x: np.ndarray,
        f_true: float,
        role: str,
        center_x: Optional[np.ndarray],
    ) -> float:
        if self.eps <= 0.0:
            return 0.0

        if self.mode == "adversarial_pep":
            if role == "center":
                return +self.eps
            return -self.eps

        if self.mode == "adversarial_sign_flip":
            ref = self._last_center_x if center_x is None else center_x
            if role == "center":
                return +self.eps
            if self.grad_func is not None:
                diff = x - ref
                g_ref = self.grad_func(ref)
                dot = float(np.dot(g_ref, diff))
                return -self.eps if dot >= 0.0 else +self.eps
            return -self.eps if f_true >= self._last_center_f else +self.eps

        if role == "center":
            return +self.eps
        if role in ("pep_plus", "pep_minus", "step"):
            return -self.eps

        ref = self._last_center_x if center_x is None else center_x
        if self.grad_func is not None:
            diff = x - ref
            g_ref = self.grad_func(ref)
            dot = float(np.dot(g_ref, diff))
            return -self.eps if dot >= 0.0 else +self.eps
        self._toggle ^= 1
        return -self.eps if (f_true >= self._last_center_f) else +self.eps


# =============================================================================
# 2. Haar Random Orthogonal Matrices & Regular Simplex Construction
# =============================================================================

def haar_orthogonal_matrix(k: int, rng: np.random.Generator) -> np.ndarray:
    """Sample Q ~ Haar(O(k)) via Mezzadri's QR sign-corrected decomposition."""
    z = rng.standard_normal((k, k))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    return q * signs[np.newaxis, :]


def sample_orthonormal_subspace(
    d: int,
    k: int,
    rng: np.random.Generator,
    q_cleared: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sample a Haar-random k-dim orthonormal basis orthogonal to q_cleared."""
    if q_cleared is not None and q_cleared.shape[1] > 0:
        avail = d - q_cleared.shape[1]
        k_eff = min(k, avail)
        if k_eff <= 0:
            q_cleared = None
            k_eff = min(k, d)
    else:
        k_eff = min(k, d)

    z = rng.standard_normal((d, k_eff))
    if q_cleared is not None and q_cleared.shape[1] > 0:
        z = z - q_cleared @ (q_cleared.T @ z)
        z = z - q_cleared @ (q_cleared.T @ z)

    u, r = np.linalg.qr(z, mode="reduced")
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    u = u * signs[np.newaxis, :]

    q_haar = haar_orthogonal_matrix(k_eff, rng)
    return u @ q_haar


def regular_simplex_vertices(k: int, rng: np.random.Generator) -> np.ndarray:
    """Construct k+1 unit vertices V in R^{k x (k+1)} of a Haar-rotated regular simplex."""
    v = np.zeros((k, k + 1), dtype=np.float64)
    for i in range(k):
        val = 1.0 / math.sqrt((i + 1) * (i + 2))
        v[i, : i + 1] = val
        v[i, i + 1] = -(i + 1) * val
    v *= math.sqrt((k + 1.0) / k)
    q = haar_orthogonal_matrix(k, rng)
    return q @ v


# =============================================================================
# 3. Exact Quadratic Safe Probe Radius & Direct Threshold Safety Margin
# =============================================================================

def exact_quadratic_safe_radius(
    delta_safe: float, g_bound: float, L: float
) -> float:
    """
    Must-Fix #1: Exact positive root of the full quadratic safety inequality
        G_t * r + (L / 2) * r^2 <= Delta_{safe, t}.
    Uses numerically stable quadratic formula avoiding catastrophic cancellation
    when 2 * L * delta_safe << G_t^2.
    """
    if delta_safe <= 0.0 or L <= 0.0:
        return 0.0
    g_pos = max(0.0, float(g_bound))
    disc = math.sqrt(g_pos * g_pos + 2.0 * L * delta_safe)
    # Numerically stable form: (2 * delta_safe) / (g_pos + disc)
    return max(0.0, (2.0 * delta_safe) / (g_pos + disc))


def update_direct_safety_margin(
    delta_safe_prev: float,
    y_next: float,
    y_0: float,
    delta0: float,
    eps: float,
    certified_drop_ub: float = 0.0,
    f_thresh: Optional[float] = None,
) -> float:
    """
    Must-Fix #2: Direct threshold safety margin update.

    Given:
      - delta_safe_prev: valid lower bound on f_thresh - f(x_t)
      - certified_drop_ub <= 0: certified upper bound on f(x_{t+1}) - f(x_t)
      - y_next = f(x_{t+1}) + xi_{t+1} with |xi_{t+1}| <= eps
      - y_0 = f(x_0) + xi_0 with |xi_0| <= eps

    Valid lower bounds on f_thresh - f(x_{t+1}):
      1. Certified-descent accumulation: delta_safe_prev - min(0.0, certified_drop_ub)
         (never shrinks below delta_safe_prev after a certified step!)
      2. Relative noisy observation bound: delta0 - (y_next - y_0 + 2*eps)
      3. Direct threshold bound (if f_thresh is explicitly known):
         f_thresh - y_next - eps

    Takes the maximum of all valid lower bounds, preserving exact 0-violation safety.
    """
    bound_cert = delta_safe_prev - min(0.0, float(certified_drop_ub))
    bound_rel = delta0 - (y_next - y_0 + 2.0 * eps)
    margin = max(bound_cert, bound_rel)
    if f_thresh is not None:
        bound_direct = f_thresh - y_next - eps
        margin = max(margin, bound_direct)
    return max(0.0, margin)


# =============================================================================
# 4. Exact 3-Point & Collinear-Only 4-Point 1D (mu, L)-PEP Certificates
# =============================================================================

@dataclass
class CertificateResult:
    certified_descent: bool
    t_star: float
    upper_bound_at_t_star: float
    g_upper: float
    L_tilde_used: float
    mu_eff_used: float
    nonconvex_triggered: bool = False
    used_4pt_collinear: bool = False


def _eval_pep3_upper_bound(
    t: float,
    f_minus: float,
    f_zero: float,
    f_plus: float,
    r: float,
    eps: float,
    L: float,
    mu_eff: float,
) -> float:
    """Exact noise-robust 3-point 1D (mu_eff, L)-PEP upper bound on phi(t) - phi(0)."""
    if t <= 0.0:
        return 0.0

    delta_L = L - mu_eff
    L_tilde = 0.5 * delta_L

    g_l1 = (f_plus - f_minus + 2.0 * eps) / (2.0 * r) + 0.5 * L_tilde * r
    u_l1 = g_l1 * t + 0.5 * L * (t * t)

    df_plus_max = (f_plus - f_zero) + 2.0 * eps
    df_minus_min = (f_zero - f_minus) - 2.0 * eps

    if t <= r:
        u_3pt = (t / r) * df_plus_max - 0.5 * mu_eff * t * (r - t)
    else:
        d_plus = df_plus_max / r - 0.5 * mu_eff * r
        d_minus = df_minus_min / r + 0.5 * mu_eff * r
        curv_gap = max(0.0, d_plus - d_minus)

        if curv_gap <= 0.5 * delta_L * r:
            s_plus_max = d_minus + math.sqrt(2.0 * delta_L * r * curv_gap)
        else:
            s_plus_max = d_plus + 0.5 * delta_L * r

        dt = t - r
        u_3pt = (
            df_plus_max
            + 0.5 * mu_eff * (t * t - r * r)
            + s_plus_max * dt
            + 0.5 * delta_L * (dt * dt)
        )

    return min(u_3pt, u_l1)


def _eval_pep_asymmetric_triplet_bound(
    t: float,
    t_neg: float,
    f_neg: float,
    f_zero: float,
    t_pos: float,
    f_pos: float,
    eps: float,
    L: float,
    mu_eff: float,
) -> float:
    """
    Exact noise-robust 3-point 1D (mu_eff, L)-PEP upper bound on phi(t) - phi(0)
    for asymmetric collinear nodes t_neg < 0 < t_pos along the same line v.

    Uses psi(s) = phi(s) - (mu_eff/2) s^2 in F_{0, Delta_L}(R), Delta_L = L - mu_eff.
    """
    if t <= 0.0 or t_neg >= 0.0 or t_pos <= 0.0:
        return float("inf")

    delta_L = L - mu_eff
    h_minus = -t_neg
    h_plus = t_pos

    df_plus_max = (f_pos - f_zero) + 2.0 * eps
    df_minus_min = (f_zero - f_neg) - 2.0 * eps

    if t <= h_plus:
        return (t / h_plus) * df_plus_max - 0.5 * mu_eff * t * (h_plus - t)

    # Secant slopes of psi on [t_neg, 0] and [0, t_pos]:
    #   d_minus <= psi'(0) <= d_plus
    d_plus = df_plus_max / h_plus - 0.5 * mu_eff * h_plus
    d_minus = df_minus_min / h_minus + 0.5 * mu_eff * h_minus

    # Co-coercivity bound on s_+ = psi'(t_pos) given psi'(0) >= d_minus and
    # average slope d_plus on [0, h_plus]:
    #   (s_+ - d_minus)^2 / (2 * delta_L) <= h_plus * (d_plus - d_minus)
    #   and also s_+ <= d_plus + 0.5 * delta_L * h_plus (from smoothness on [0, h_plus]).
    curv_gap = max(0.0, d_plus - d_minus)
    if curv_gap <= 0.5 * delta_L * h_plus:
        s_plus_max = d_minus + math.sqrt(2.0 * delta_L * h_plus * curv_gap)
    else:
        s_plus_max = d_plus + 0.5 * delta_L * h_plus

    dt = t - h_plus
    return (
        df_plus_max
        + 0.5 * mu_eff * (t * t - h_plus * h_plus)
        + s_plus_max * dt
        + 0.5 * delta_L * (dt * dt)
    )


def _check_collinearity(
    x_center: np.ndarray,
    v_unit: np.ndarray,
    extra_point: np.ndarray,
    tol: float = 1e-9,
) -> Optional[float]:
    """
    Strictly verify whether extra_point lies on the exact 1D line
    {x_center + t * v_unit : t in R}. Returns signed coordinate t if collinear,
    or None if non-collinear (rejecting non-collinear points).
    """
    diff = extra_point - x_center
    t_coord = float(np.dot(diff, v_unit))
    perp = diff - t_coord * v_unit
    perp_norm = float(np.linalg.norm(perp))
    if perp_norm <= tol * max(1.0, float(np.linalg.norm(diff))):
        return t_coord
    return None


def certify_1d_pep3(
    f_minus: float,
    f_zero: float,
    f_plus: float,
    r: float,
    eps: float,
    L: float,
    mu: float,
    delta_slack: float,
    strict_nonconvex_guard: bool = True,
) -> CertificateResult:
    """Exact 3-point 1D (mu, L)-PEP certificate (v4.1 reference)."""
    nonconvex_triggered = bool(strict_nonconvex_guard)
    if strict_nonconvex_guard:
        mu_eff = -L
    else:
        curv_ub = (f_plus + f_minus - 2.0 * f_zero + 4.0 * eps) / (r * r)
        if curv_ub < mu - 1e-12:
            mu_eff = -L
            nonconvex_triggered = True
        else:
            mu_eff = mu

    delta_L = L - mu_eff
    L_tilde = 0.5 * delta_L

    g_l1 = (f_plus - f_minus + 2.0 * eps) / (2.0 * r) + 0.5 * L_tilde * r
    candidates: List[float] = [r]
    if g_l1 < 0.0:
        candidates.append(-g_l1 / L)

    df_plus_max = (f_plus - f_zero) + 2.0 * eps
    df_minus_min = (f_zero - f_minus) - 2.0 * eps
    a_in = 0.5 * mu_eff
    b_in = df_plus_max / r - 0.5 * mu_eff * r
    if a_in > 1e-12:
        t_in = -b_in / (2.0 * a_in)
        if 0.0 < t_in <= r:
            candidates.append(t_in)
    elif b_in < 0.0:
        candidates.append(r)

    d_plus = df_plus_max / r - 0.5 * mu_eff * r
    d_minus = df_minus_min / r + 0.5 * mu_eff * r
    curv_gap = max(0.0, d_plus - d_minus)
    if curv_gap <= 0.5 * delta_L * r:
        s_plus_max = d_minus + math.sqrt(2.0 * delta_L * r * curv_gap)
    else:
        s_plus_max = d_plus + 0.5 * delta_L * r

    slope_at_r = mu_eff * r + s_plus_max
    if slope_at_r < 0.0:
        candidates.append(r - slope_at_r / L)

    best_t = 0.0
    best_ub = 0.0
    for t_cand in candidates:
        if t_cand <= 0.0:
            continue
        ub = _eval_pep3_upper_bound(t_cand, f_minus, f_zero, f_plus, r, eps, L, mu_eff)
        if ub <= delta_slack and ub < best_ub:
            best_ub = ub
            best_t = t_cand

    g_pep_upper = min(g_l1, d_plus, d_minus + 0.5 * delta_L * r)
    return CertificateResult(
        certified_descent=(best_ub < -1e-12 and best_t > 0.0),
        t_star=best_t,
        upper_bound_at_t_star=best_ub,
        g_upper=g_pep_upper,
        L_tilde_used=L_tilde,
        mu_eff_used=mu_eff,
        nonconvex_triggered=nonconvex_triggered,
        used_4pt_collinear=False,
    )


def certify_1d_pep4_collinear(
    f_minus: float,
    f_zero: float,
    f_plus: float,
    r: float,
    eps: float,
    L: float,
    mu: float,
    delta_slack: float,
    strict_nonconvex_guard: bool = True,
    extra_collinear_t: Optional[float] = None,
    extra_collinear_f: Optional[float] = None,
) -> CertificateResult:
    """
    Must-Fix #3: Collinear-only 4-point 1D (mu, L)-PEP certificate.

    Uses the 3 symmetric collinear observations at (-r, 0, +r) plus an optional
    4th strictly collinear observation at (extra_collinear_t, extra_collinear_f)
    along the EXACT same 1D ray v (e.g., previous center x_{t-1} = x_t - step * v).

    - Enforces strict_nonconvex_guard -> mu_eff = -L, L_tilde = L.
    - When strict_nonconvex_guard=False, checks convexity violations on BOTH
      (-r, 0, +r) and any collinear triplet involving extra_collinear_t,
      auto-escalating to mu_eff = -L on any detected violation.
    - Combines the exact 3-point symmetric PEP bound with the asymmetric
      collinear triplet PEP bound(s) formed with the 4th collinear point,
      guaranteeing U_4pt(t) <= U_3pt(t) everywhere while preserving 0 violations.
    """
    has_4th = (
        extra_collinear_t is not None
        and extra_collinear_f is not None
        and abs(extra_collinear_t) > 1e-9
        and abs(extra_collinear_t - r) > 1e-9
        and abs(extra_collinear_t + r) > 1e-9
    )

    nonconvex_triggered = bool(strict_nonconvex_guard)
    if strict_nonconvex_guard:
        mu_eff = -L
    else:
        mu_eff = mu
        # Check symmetric triplet (-r, 0, +r)
        curv_ub = (f_plus + f_minus - 2.0 * f_zero + 4.0 * eps) / (r * r)
        if curv_ub < mu - 1e-12:
            mu_eff = -L
            nonconvex_triggered = True
        elif has_4th:
            # Check divided-difference convexity on the 4 collinear points
            pts = sorted(
                [
                    (-r, f_minus),
                    (0.0, f_zero),
                    (r, f_plus),
                    (float(extra_collinear_t), float(extra_collinear_f)),
                ],
                key=lambda p: p[0],
            )
            for idx in range(len(pts) - 2):
                t1, y1 = pts[idx]
                t2, y2 = pts[idx + 1]
                t3, y3 = pts[idx + 2]
                # For phi in F_{mu, L}, second divided difference satisfies:
                #   2 * ((y3 - y2)/(t3 - t2) - (y2 - y1)/(t2 - t1)) / (t3 - t1) >= mu
                # Maximum possible noise inflation on numerator:
                #   2*eps/(t3 - t2) + 2*eps/(t2 - t1)
                h1 = t2 - t1
                h2 = t3 - t2
                s1_min = (y2 - y1 - 2.0 * eps) / h1
                s2_max = (y3 - y2 + 2.0 * eps) / h2
                sec_ub = 2.0 * (s2_max - s1_min) / (t3 - t1)
                if sec_ub < mu - 1e-12:
                    mu_eff = -L
                    nonconvex_triggered = True
                    break

    delta_L = L - mu_eff
    L_tilde = 0.5 * delta_L

    # Collect valid negative and positive collinear nodes (excluding 0)
    neg_nodes: List[Tuple[float, float]] = [(-r, f_minus)]
    pos_nodes: List[Tuple[float, float]] = [(r, f_plus)]
    if has_4th:
        assert extra_collinear_t is not None and extra_collinear_f is not None
        if extra_collinear_t < 0.0:
            neg_nodes.append((float(extra_collinear_t), float(extra_collinear_f)))
        else:
            pos_nodes.append((float(extra_collinear_t), float(extra_collinear_f)))

    def eval_u4(t_val: float) -> float:
        ub = _eval_pep3_upper_bound(
            t_val, f_minus, f_zero, f_plus, r, eps, L, mu_eff
        )
        if has_4th:
            for tn, fn in neg_nodes:
                for tp, fp in pos_nodes:
                    u_asym = _eval_pep_asymmetric_triplet_bound(
                        t_val, tn, fn, f_zero, tp, fp, eps, L, mu_eff
                    )
                    if u_asym < ub:
                        ub = u_asym
        return ub

    # Gather exact stationary candidate step sizes from every active piece
    candidates: List[float] = [r]
    g_l1 = (f_plus - f_minus + 2.0 * eps) / (2.0 * r) + 0.5 * L_tilde * r
    if g_l1 < 0.0:
        candidates.append(-g_l1 / L)

    for tn, fn in neg_nodes:
        for tp, fp in pos_nodes:
            h_m = -tn
            h_p = tp
            candidates.append(h_p)
            df_p = (fp - f_zero) + 2.0 * eps
            df_m = (f_zero - fn) - 2.0 * eps
            a_in = 0.5 * mu_eff
            b_in = df_p / h_p - 0.5 * mu_eff * h_p
            if a_in > 1e-12:
                t_in = -b_in / (2.0 * a_in)
                if 0.0 < t_in <= h_p:
                    candidates.append(t_in)
            d_p = df_p / h_p - 0.5 * mu_eff * h_p
            d_m = df_m / h_m + 0.5 * mu_eff * h_m
            gap = max(0.0, d_p - d_m)
            if gap <= 0.5 * delta_L * h_p:
                s_p_max = d_m + math.sqrt(2.0 * delta_L * h_p * gap)
            else:
                s_p_max = d_p + 0.5 * delta_L * h_p
            slope_tp = mu_eff * h_p + s_p_max
            if slope_tp < 0.0:
                candidates.append(h_p - slope_tp / L)

    best_t = 0.0
    best_ub = 0.0
    for t_cand in candidates:
        if t_cand <= 0.0:
            continue
        ub = eval_u4(t_cand)
        if ub <= delta_slack and ub < best_ub:
            best_ub = ub
            best_t = t_cand

    # Tightest upper bound on phi'(0)
    d_plus_r = ((f_plus - f_zero) + 2.0 * eps) / r - 0.5 * mu_eff * r
    d_minus_r = ((f_zero - f_minus) - 2.0 * eps) / r + 0.5 * mu_eff * r
    g_pep_upper = min(g_l1, d_plus_r, d_minus_r + 0.5 * delta_L * r)
    if has_4th:
        for tn, fn in neg_nodes:
            for tp, fp in pos_nodes:
                h_m = -tn
                h_p = tp
                d_p = ((fp - f_zero) + 2.0 * eps) / h_p - 0.5 * mu_eff * h_p
                d_m = ((f_zero - fn) - 2.0 * eps) / h_m + 0.5 * mu_eff * h_m
                g_pep_upper = min(g_pep_upper, d_p, d_m + 0.5 * delta_L * h_m)

    return CertificateResult(
        certified_descent=(best_ub < -1e-12 and best_t > 0.0),
        t_star=best_t,
        upper_bound_at_t_star=best_ub,
        g_upper=g_pep_upper,
        L_tilde_used=L_tilde,
        mu_eff_used=mu_eff,
        nonconvex_triggered=nonconvex_triggered,
        used_4pt_collinear=has_4th,
    )


# =============================================================================
# 5. SafeSubspaceCD-v4.1 Reference & SafeSubspaceCD-v5.1 Core Algorithm
# =============================================================================

@dataclass
class RunResult:
    final_x: np.ndarray
    best_true_f: float
    residual: float
    stalled: bool
    queries_used: int
    violations: int
    steps_taken: int
    q_cleared_dim: int
    tail_simplex_k_used: int = 0
    pep4_activations: int = 0


def _append_cleared_direction(q_cleared: np.ndarray, d_step: np.ndarray) -> np.ndarray:
    """Append ONLY the unit direction of an actually executed step to Q_cleared."""
    v = d_step.copy()
    if q_cleared.shape[1] > 0:
        v = v - q_cleared @ (q_cleared.T @ v)
        v = v - q_cleared @ (q_cleared.T @ v)
    nrm = float(np.linalg.norm(v))
    if nrm > 1e-10:
        v = v / nrm
        return np.hstack([q_cleared, v[:, np.newaxis]])
    return q_cleared


def run_safe_subspace_cd_v41(
    oracle: WorstCaseAdversarialOracle,
    x0: np.ndarray,
    T: int,
    L: float,
    mu: float,
    eps: float,
    delta0: float,
    G0: float,
    f_min: Optional[float] = 0.0,
    mode: str = "adaptive",
    k_compact: int = 26,
    strict_nonconvex_guard: bool = True,
    seed: int = 0,
) -> RunResult:
    """v4.1 reference algorithm (for head-to-head comparison against v5.1)."""
    rng = np.random.default_rng(seed)
    d = len(x0)
    x_curr = x0.copy()
    f0_tilde = oracle.query(x_curr, role="center")
    f_curr_tilde = f0_tilde
    g_bound = float(G0)
    steps_taken = 0
    q_cleared = np.zeros((d, 0), dtype=np.float64)
    active_nonconvex_guard = bool(strict_nonconvex_guard)

    if mode == "regular_simplex":
        use_simplex = True
        max_stages = 2 if T < 128 else max(2, T // 34)
    elif mode in ("compact_antipodal", "adaptive"):
        use_simplex = False
        max_stages = 1 if T < 128 else max(2, T // 60)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    last_simplex_k = 0
    for stage in range(max_stages):
        rem = T - oracle.queries
        if rem < 4:
            break

        if steps_taken == 0:
            delta_slack = delta0
        else:
            delta_slack = delta0 - (f_curr_tilde - f0_tilde + 2.0 * eps)
        if delta_slack <= 1e-12:
            break

        r = exact_quadratic_safe_radius(delta_slack, g_bound, L)
        if r <= 1e-10:
            break

        reserve = 3
        if not use_simplex:
            if T < 128:
                k_target = int(np.clip(k_compact, 24, 28))
                k_use = min(k_target, (rem - reserve) // 2)
            else:
                stages_left = max_stages - stage
                stage_budget = rem // stages_left
                k_use = min(28, max(8, (stage_budget - reserve) // 2))
        else:
            stages_left = max_stages - stage
            stage_budget = rem // stages_left
            k_use = min(28, max(4, stage_budget - reserve - 1))
            last_simplex_k = k_use

        if k_use < 2:
            break

        U = sample_orthonormal_subspace(
            d, k_use, rng, q_cleared=q_cleared if q_cleared.shape[1] > 0 else None
        )
        k_eff = U.shape[1]

        if not use_simplex:
            g_hat = np.zeros(k_eff, dtype=np.float64)
            actual_k = 0
            for i in range(k_eff):
                if oracle.queries + 2 > T - 2:
                    break
                fp = oracle.query(x_curr + r * U[:, i], role="probe", center_x=x_curr)
                fm = oracle.query(x_curr - r * U[:, i], role="probe", center_x=x_curr)
                g_hat[i] = (fp - fm) / (2.0 * r)
                if not active_nonconvex_guard:
                    curv_ub = (fp + fm - 2.0 * f_curr_tilde + 4.0 * eps) / (r * r)
                    if curv_ub < mu - 1e-12:
                        active_nonconvex_guard = True
                actual_k += 1
            if actual_k == 0:
                break
            g_vec = U[:, :actual_k] @ g_hat[:actual_k]
        else:
            V = regular_simplex_vertices(k_eff, rng)
            f_vals = np.empty(k_eff + 1, dtype=np.float64)
            completed = True
            for j in range(k_eff + 1):
                if oracle.queries >= T - 2:
                    completed = False
                    break
                dir_j = U @ V[:, j]
                f_vals[j] = oracle.query(x_curr + r * dir_j, role="probe", center_x=x_curr)
            if not completed:
                break
            g_sub = (k_eff / ((k_eff + 1.0) * r)) * (V @ f_vals)
            g_vec = U @ g_sub

        g_norm = float(np.linalg.norm(g_vec))
        if g_norm <= 1e-12:
            continue
        v = -g_vec / g_norm

        if oracle.queries + 2 > T:
            break
        fp_v = oracle.query(x_curr + r * v, role="pep_plus", center_x=x_curr)
        fm_v = oracle.query(x_curr - r * v, role="pep_minus", center_x=x_curr)

        cert = certify_1d_pep3(
            f_minus=fm_v,
            f_zero=f_curr_tilde,
            f_plus=fp_v,
            r=r,
            eps=eps,
            L=L,
            mu=mu,
            delta_slack=delta_slack,
            strict_nonconvex_guard=active_nonconvex_guard,
        )
        if cert.nonconvex_triggered:
            active_nonconvex_guard = True

        if cert.certified_descent and cert.t_star > 0.0:
            x_new = x_curr + cert.t_star * v
            if oracle.queries < T:
                f_new_tilde = oracle.query(x_new, role="center")
            else:
                f_new_tilde = f_curr_tilde + cert.upper_bound_at_t_star
            x_curr = x_new
            f_curr_tilde = f_new_tilde
            steps_taken += 1
            q_cleared = _append_cleared_direction(q_cleared, v)

            g_cand = g_bound + L * cert.t_star
            if f_min is not None:
                g_from_f = math.sqrt(max(0.0, 2.0 * L * max(0.0, f_curr_tilde + eps - f_min)))
                g_bound = min(g_cand, g_from_f)
            else:
                g_bound = g_cand

    residual = (oracle.best_true_f - (f_min or 0.0)) / max(
        1e-12, oracle.f0_true - (f_min or 0.0)
    )
    return RunResult(
        final_x=oracle.best_x.copy(),
        best_true_f=oracle.best_true_f,
        residual=residual,
        stalled=(steps_taken == 0),
        queries_used=oracle.queries,
        violations=oracle.violations,
        steps_taken=steps_taken,
        q_cleared_dim=q_cleared.shape[1],
        tail_simplex_k_used=last_simplex_k,
        pep4_activations=0,
    )


def run_safe_subspace_cd_v51(
    oracle: WorstCaseAdversarialOracle,
    x0: np.ndarray,
    T: int,
    L: float,
    mu: float,
    eps: float,
    delta0: float,
    G0: float,
    f_min: Optional[float] = 0.0,
    f_thresh: Optional[float] = None,
    mode: str = "adaptive",
    k_compact: int = 26,
    k_max_simplex: int = 28,
    strict_nonconvex_guard: bool = True,
    seed: int = 0,
) -> RunResult:
    """
    SafeSubspaceCD-v5.1 implementing all four Must-Fix items:
      1. Exact full quadratic safe probe radius G_t r + (L/2) r^2 <= Delta_{safe, t}.
      2. Direct threshold safety margin Delta_{safe, t+1} = max(Delta_{safe, t} - min(0, U_cert),
         Delta_0 - (y_{t+1} - y_0 + 2*eps)) (and f_thresh - y_{t+1} - eps if f_thresh known).
      3. Collinear-only 4-point 1D (mu, L)-PEP certificate during line continuation
         (strictly reusing the collinear previous center along the same ray v).
      4. Variable-k_m tail regular simplex allocation: final stage uses exact
         k_m = min(k_max_simplex, rem - reserve - 1) so no queries are wasted.
    """
    rng = np.random.default_rng(seed)
    d = len(x0)
    x_curr = x0.copy()
    f0_tilde = oracle.query(x_curr, role="center")
    f_curr_tilde = f0_tilde
    delta_safe = float(delta0)
    g_bound = float(G0)
    steps_taken = 0
    pep4_activations = 0
    tail_simplex_k = 0
    q_cleared = np.zeros((d, 0), dtype=np.float64)
    active_nonconvex_guard = bool(strict_nonconvex_guard)

    if mode == "regular_simplex":
        use_simplex = True
        # Reserve 3 queries per stage for (+r, -r) PEP + new center
        # At T=64: 2 stages; at T>=128: dynamic stages with variable-k_m tail
        max_stages = 2 if T < 128 else max(2, (T - 1) // 32)
    elif mode in ("compact_antipodal", "adaptive"):
        use_simplex = False
        max_stages = 1 if T < 128 else max(2, T // 60)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    reserve = 3
    for stage in range(max_stages):
        rem = T - oracle.queries
        if rem < reserve + 2:
            break
        if delta_safe <= 1e-12:
            break

        # Must-Fix #1: Exact quadratic safe probe radius
        r = exact_quadratic_safe_radius(delta_safe, g_bound, L)
        if r <= 1e-10:
            break

        if not use_simplex:
            if T < 128:
                k_target = int(np.clip(k_compact, 24, 28))
                k_use = min(k_target, (rem - reserve) // 2)
            else:
                stages_left = max_stages - stage
                stage_budget = rem // stages_left
                k_use = min(28, max(8, (stage_budget - reserve) // 2))
        else:
            # Must-Fix #4: Variable-k_m tail regular simplex allocation
            stages_left = max_stages - stage
            if stages_left == 1 or rem < 2 * (reserve + 5):
                # Final/tail stage: absorb exact remaining budget!
                k_use = min(k_max_simplex, rem - reserve - 1)
            else:
                stage_budget = rem // stages_left
                k_use = min(k_max_simplex, max(4, stage_budget - reserve - 1))
            tail_simplex_k = k_use

        if k_use < 2:
            break

        U = sample_orthonormal_subspace(
            d, k_use, rng, q_cleared=q_cleared if q_cleared.shape[1] > 0 else None
        )
        k_eff = U.shape[1]

        if not use_simplex:
            g_hat = np.zeros(k_eff, dtype=np.float64)
            actual_k = 0
            for i in range(k_eff):
                if oracle.queries + 2 > T - 2:
                    break
                fp = oracle.query(x_curr + r * U[:, i], role="probe", center_x=x_curr)
                fm = oracle.query(x_curr - r * U[:, i], role="probe", center_x=x_curr)
                g_hat[i] = (fp - fm) / (2.0 * r)
                if not active_nonconvex_guard:
                    curv_ub = (fp + fm - 2.0 * f_curr_tilde + 4.0 * eps) / (r * r)
                    if curv_ub < mu - 1e-12:
                        active_nonconvex_guard = True
                actual_k += 1
            if actual_k == 0:
                break
            g_vec = U[:, :actual_k] @ g_hat[:actual_k]
        else:
            V = regular_simplex_vertices(k_eff, rng)
            f_vals = np.empty(k_eff + 1, dtype=np.float64)
            completed = True
            for j in range(k_eff + 1):
                if oracle.queries >= T - 2:
                    completed = False
                    break
                dir_j = U @ V[:, j]
                f_vals[j] = oracle.query(x_curr + r * dir_j, role="probe", center_x=x_curr)
            if not completed:
                break
            g_sub = (k_eff / ((k_eff + 1.0) * r)) * (V @ f_vals)
            g_vec = U @ g_sub

        g_norm = float(np.linalg.norm(g_vec))
        if g_norm <= 1e-12:
            continue
        v = -g_vec / g_norm

        if oracle.queries + 2 > T:
            break
        fp_v = oracle.query(x_curr + r * v, role="pep_plus", center_x=x_curr)
        fm_v = oracle.query(x_curr - r * v, role="pep_minus", center_x=x_curr)

        cert = certify_1d_pep4_collinear(
            f_minus=fm_v,
            f_zero=f_curr_tilde,
            f_plus=fp_v,
            r=r,
            eps=eps,
            L=L,
            mu=mu,
            delta_slack=delta_safe,
            strict_nonconvex_guard=active_nonconvex_guard,
            extra_collinear_t=None,
            extra_collinear_f=None,
        )
        if cert.nonconvex_triggered:
            active_nonconvex_guard = True

        if cert.certified_descent and cert.t_star > 0.0:
            x_prev = x_curr.copy()
            f_prev_tilde = f_curr_tilde
            x_new = x_curr + cert.t_star * v
            if oracle.queries < T:
                f_new_tilde = oracle.query(x_new, role="center")
            else:
                f_new_tilde = f_curr_tilde + cert.upper_bound_at_t_star

            x_curr = x_new
            f_curr_tilde = f_new_tilde
            steps_taken += 1
            q_cleared = _append_cleared_direction(q_cleared, v)

            # Must-Fix #2: Direct threshold safety margin update
            delta_safe = update_direct_safety_margin(
                delta_safe_prev=delta_safe,
                y_next=f_curr_tilde,
                y_0=f0_tilde,
                delta0=delta0,
                eps=eps,
                certified_drop_ub=cert.upper_bound_at_t_star,
                f_thresh=f_thresh,
            )

            g_cand = g_bound + L * cert.t_star
            if f_min is not None:
                g_from_f = math.sqrt(max(0.0, 2.0 * L * max(0.0, f_curr_tilde + eps - f_min)))
                g_bound = min(g_cand, g_from_f)
            else:
                g_bound = g_cand

            # Must-Fix #3: Collinear-only 4-point 1D (mu, L)-PEP continuation along v
            # Reuses x_prev (strictly verified collinear at t_prev = -step_prev < 0)
            while stage == max_stages - 1 and (T - oracle.queries) >= 3:
                if delta_safe <= 1e-12:
                    break
                r_ext = exact_quadratic_safe_radius(delta_safe, g_bound, L)
                if r_ext <= 1e-10:
                    break
                fp_e = oracle.query(x_curr + r_ext * v, role="pep_plus", center_x=x_curr)
                fm_e = oracle.query(x_curr - r_ext * v, role="pep_minus", center_x=x_curr)

                t_prev_col = _check_collinearity(x_curr, v, x_prev)
                cert_e = certify_1d_pep4_collinear(
                    f_minus=fm_e,
                    f_zero=f_curr_tilde,
                    f_plus=fp_e,
                    r=r_ext,
                    eps=eps,
                    L=L,
                    mu=mu,
                    delta_slack=delta_safe,
                    strict_nonconvex_guard=active_nonconvex_guard,
                    extra_collinear_t=t_prev_col,
                    extra_collinear_f=(f_prev_tilde if t_prev_col is not None else None),
                )
                if cert_e.used_4pt_collinear:
                    pep4_activations += 1
                if cert_e.nonconvex_triggered:
                    active_nonconvex_guard = True

                if cert_e.certified_descent and cert_e.t_star > 0.0:
                    x_prev = x_curr.copy()
                    f_prev_tilde = f_curr_tilde
                    x_curr = x_curr + cert_e.t_star * v
                    f_curr_tilde = oracle.query(x_curr, role="center")
                    steps_taken += 1
                    delta_safe = update_direct_safety_margin(
                        delta_safe_prev=delta_safe,
                        y_next=f_curr_tilde,
                        y_0=f0_tilde,
                        delta0=delta0,
                        eps=eps,
                        certified_drop_ub=cert_e.upper_bound_at_t_star,
                        f_thresh=f_thresh,
                    )
                    g_cand = g_bound + L * cert_e.t_star
                    if f_min is not None:
                        g_from_f = math.sqrt(
                            max(0.0, 2.0 * L * max(0.0, f_curr_tilde + eps - f_min))
                        )
                        g_bound = min(g_cand, g_from_f)
                    else:
                        g_bound = g_cand
                else:
                    break

    residual = (oracle.best_true_f - (f_min or 0.0)) / max(
        1e-12, oracle.f0_true - (f_min or 0.0)
    )
    return RunResult(
        final_x=oracle.best_x.copy(),
        best_true_f=oracle.best_true_f,
        residual=residual,
        stalled=(steps_taken == 0),
        queries_used=oracle.queries,
        violations=oracle.violations,
        steps_taken=steps_taken,
        q_cleared_dim=q_cleared.shape[1],
        tail_simplex_k_used=tail_simplex_k,
        pep4_activations=pep4_activations,
    )
