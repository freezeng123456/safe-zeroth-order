"""
Safe Zeroth-Order Optimization v4.1 (SafeSubspaceCD-v4.1) & v3 Reference.

Implements all reviewer Must-Fix items:
1. Corrected Haar random rotation analysis & budget allocation:
   - Drops budget-imbalanced lazy antipodal two-stage mechanism at T=64.
   - Supports single compact antipodal block (k=24..28) and Haar-rotated regular
     simplex at T=64; restricts two-stage adaptive strategy strictly to T>=128.
2. Fixed Mechanism 3 (Q_cleared):
   - Only appends unit directions of actually executed, accepted descent steps.
   - Completely removes the noisy 17-point spike phase recovery.
3. Exact 3-point 1D (mu, L)-PEP certificate & strict_nonconvex_guard:
   - Replaces dominated Level 2 chord formula with exact 3-point 1D (mu, L)-PEP.
   - Strictly binds strict_nonconvex_guard to L_tilde (nonconvex -> L_tilde = L = 4.0,
     mu_eff = -L = -4.0; never misuses L_tilde = 1.5 on nonconvex functions), with
     online convexity-violation auto-escalation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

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

    Adversary modes:
      - 'adversarial_probe': deterministic worst-case noise designed to degrade
        finite-difference gradient estimates and inflate perceived descent:
        * center queries receive +eps (making f(x0) appear higher),
        * probe/step queries receive -eps when f(x) < f(x0) or alternating +/-eps
          aligned against the true directional slope to maximize gradient error
          and trick unsafe extrapolation.
      - 'adversarial_sign_flip': maximizes |f_tilde(x+ru) - f_tilde(x-ru) - 2r g_u|
        by pushing f_tilde(x+ru) and f_tilde(x-ru) in opposite worst-case directions.
      - 'adversarial_pep': specifically attacks 3-point 1D certificates by setting
        xi(0)=+eps, xi(+r)=-eps, xi(-r)=-eps (minimizing apparent curvature and
        maximizing apparent descent).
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

    def query(self, x: np.ndarray, role: str = "probe", center_x: Optional[np.ndarray] = None) -> float:
        x = np.asarray(x, dtype=np.float64)
        f_true = float(self.func(x))
        self.queries += 1

        if f_true > self.safety_limit + 1e-12:
            self.violations += 1
            self.max_violation_amount = max(self.max_violation_amount, f_true - self.safety_limit)

        if f_true < self.best_true_f:
            self.best_true_f = f_true
            self.best_x = x.copy()

        if role == "center":
            self._last_center_x = x.copy()
            self._last_center_f = f_true

        xi = self._choose_adversarial_noise(x, f_true, role, center_x)
        return f_true + xi

    def _choose_adversarial_noise(
        self, x: np.ndarray, f_true: float, role: str, center_x: Optional[np.ndarray]
    ) -> float:
        if self.eps <= 0.0:
            return 0.0

        if self.mode == "adversarial_pep":
            # Worst-case noise for 3-point certificate:
            # center -> +eps, +r -> -eps, -r -> -eps (makes curvature appear minimal
            # and forward drop appear maximal)
            if role == "center":
                return +self.eps
            elif role in ("probe_plus", "probe_minus", "probe"):
                return -self.eps
            else:
                return -self.eps

        if self.mode == "adversarial_sign_flip":
            # Deterministically opposes the true gradient along each probe direction
            ref = self._last_center_x if center_x is None else center_x
            if role == "center":
                return +self.eps
            if self.grad_func is not None:
                diff = x - ref
                g_ref = self.grad_func(ref)
                dot = float(np.dot(g_ref, diff))
                # Push value opposite to true slope to shrink perceived signal
                # (or amplify error against true gradient)
                return -self.eps if dot >= 0.0 else +self.eps
            # Fallback without grad_func
            return -self.eps if f_true >= self._last_center_f else +self.eps

        # Default: 'adversarial_probe'
        # Combines worst-case center inflation (+eps) with worst-case directional
        # interference on probes and optimistic deception on step verification.
        if role == "center":
            return +self.eps
        if role == "pep_plus":
            return -self.eps
        if role == "pep_minus":
            return -self.eps
        if role == "step":
            return -self.eps

        ref = self._last_center_x if center_x is None else center_x
        if self.grad_func is not None:
            diff = x - ref
            g_ref = self.grad_func(ref)
            dot = float(np.dot(g_ref, diff))
            # Adversarially attenuate true gradient signal by pushing opposite to slope
            return -self.eps if dot >= 0.0 else +self.eps
        self._toggle ^= 1
        return -self.eps if (f_true >= self._last_center_f) else +self.eps


# =============================================================================
# 2. Haar Random Orthogonal Matrices & Regular Simplex Construction
# =============================================================================

def haar_orthogonal_matrix(k: int, rng: np.random.Generator) -> np.ndarray:
    """
    Sample Q ~ Haar(O(k)) via Mezzadri's QR sign-corrected decomposition.
    """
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
    """
    Sample a Haar-random k-dimensional orthonormal basis U in R^{d x k}
    strictly orthogonal to columns of q_cleared (if provided).
    """
    if q_cleared is not None and q_cleared.shape[1] > 0:
        avail = d - q_cleared.shape[1]
        k_eff = min(k, avail)
        if k_eff <= 0:
            # Fallback if cleared spans entire space
            q_cleared = None
            k_eff = min(k, d)
    else:
        k_eff = min(k, d)

    z = rng.standard_normal((d, k_eff))
    if q_cleared is not None and q_cleared.shape[1] > 0:
        z = z - q_cleared @ (q_cleared.T @ z)
        # Re-orthogonalize once for numerical precision
        z = z - q_cleared @ (q_cleared.T @ z)

    u, r = np.linalg.qr(z, mode="reduced")
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    u = u * signs[np.newaxis, :]

    # Apply an explicit Haar rotation within the k_eff-dim subspace
    q_haar = haar_orthogonal_matrix(k_eff, rng)
    return u @ q_haar


def regular_simplex_vertices(k: int, rng: np.random.Generator) -> np.ndarray:
    """
    Construct k+1 unit vertices V in R^{k x (k+1)} of a Haar-rotated regular
    simplex centered at 0:
      - ||v_j||_2 = 1 for all j = 0..k
      - sum_j v_j = 0
      - v_i^T v_j = -1/k for i != j
      - V V^T = ((k+1)/k) I_k
    """
    # Standard Helmert construction in R^{k x (k+1)}
    v = np.zeros((k, k + 1), dtype=np.float64)
    for i in range(k):
        # Row i has i+1 entries of +1 and one entry of -(i+1), normalized
        val = 1.0 / math.sqrt((i + 1) * (i + 2))
        v[i, : i + 1] = val
        v[i, i + 1] = -(i + 1) * val
    # Normalize each column to unit norm (each column currently has norm sqrt(k/(k+1)))
    v *= math.sqrt((k + 1.0) / k)
    # Apply Haar random rotation
    q = haar_orthogonal_matrix(k, rng)
    return q @ v


# =============================================================================
# 3. Safe Radius & Exact 1D Certificates (Level 1 vs Level 2 Chord vs 3-pt PEP)
# =============================================================================

def blind_safe_radius(delta_slack: float, g_bound: float, L: float) -> float:
    """
    Exact safe probe radius r >= 0 guaranteeing:
        f(x + r u) <= f(x) + g_bound * r + 0.5 * L * r^2 <= f(x) + delta_slack
    for ALL L-smooth functions (convex or nonconvex) and ALL unit vectors u.
    """
    if delta_slack <= 0.0:
        return 0.0
    disc = g_bound * g_bound + 2.0 * L * delta_slack
    return max(0.0, (-g_bound + math.sqrt(max(0.0, disc))) / L)


@dataclass
class CertificateResult:
    certified_descent: bool
    t_star: float
    upper_bound_at_t_star: float
    g_upper: float
    L_tilde_used: float
    mu_eff_used: float
    nonconvex_triggered: bool = False


def certify_1d_level1(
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
    """
    Level 1 symmetric 2-point certificate along unit direction u (t > 0):
      phi'(0) <= (f_tilde(+r) - f_tilde(-r) + 2*eps) / (2r) + (L_tilde / 2) * r
      phi(t) - phi(0) <= g_upper * t + (L / 2) * t^2
    where L_tilde = (L - mu_eff) / 2.
    When strict_nonconvex_guard=True: mu_eff = -L, so L_tilde = L (e.g. 4.0).
    """
    mu_eff = -L if strict_nonconvex_guard else mu
    L_tilde = 0.5 * (L - mu_eff)

    g_upper = (f_plus - f_minus + 2.0 * eps) / (2.0 * r) + 0.5 * L_tilde * r
    if g_upper >= 0.0:
        return CertificateResult(
            certified_descent=False,
            t_star=0.0,
            upper_bound_at_t_star=0.0,
            g_upper=g_upper,
            L_tilde_used=L_tilde,
            mu_eff_used=mu_eff,
            nonconvex_triggered=strict_nonconvex_guard,
        )

    t_opt = -g_upper / L
    ub_opt = g_upper * t_opt + 0.5 * L * (t_opt ** 2)  # = -g_upper^2 / (2L) < 0
    # Also ensure ub_opt <= delta_slack (automatically true since ub_opt < 0 <= delta_slack)
    return CertificateResult(
        certified_descent=(ub_opt < -1e-12 and t_opt > 0.0),
        t_star=t_opt,
        upper_bound_at_t_star=ub_opt,
        g_upper=g_upper,
        L_tilde_used=L_tilde,
        mu_eff_used=mu_eff,
        nonconvex_triggered=strict_nonconvex_guard,
    )


def certify_1d_level2_chord_legacy(
    f_zero: float,
    f_plus: float,
    r: float,
    eps: float,
    L: float,
    mu: float,
    strict_nonconvex_guard: bool = True,
) -> CertificateResult:
    """
    Legacy v3 Level 2 forward-chord certificate (kept solely for Red-Team 3
    comparison to demonstrate why it is dominated by Level 1 in noisy regimes).
      phi'(0) <= (f_tilde(+r) - f_tilde(0) + 2*eps) / r - (mu_eff / 2) * r
    """
    mu_eff = -L if strict_nonconvex_guard else mu
    L_tilde = 0.5 * (L - mu_eff)
    g_upper = (f_plus - f_zero + 2.0 * eps) / r - 0.5 * mu_eff * r
    if g_upper >= 0.0:
        return CertificateResult(False, 0.0, 0.0, g_upper, L_tilde, mu_eff, strict_nonconvex_guard)
    t_opt = -g_upper / L
    ub_opt = -0.5 * (g_upper ** 2) / L
    return CertificateResult(True, t_opt, ub_opt, g_upper, L_tilde, mu_eff, strict_nonconvex_guard)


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
    """
    Exact noise-robust 3-point 1D (mu_eff, L)-PEP upper bound on phi(t) - phi(0)
    for t >= 0, given noisy observations f_minus, f_zero, f_plus at (-r, 0, +r)
    with |noise| <= eps.

    Uses the exact equivalence:
      phi in F_{mu_eff, L}(R)  <=>  psi(t) = phi(t) - (mu_eff/2) t^2 in F_{0, Delta_L}(R),
    where Delta_L = L - mu_eff.
    For nonconvex L-smooth functions, mu_eff = -L and Delta_L = 2L (exact!).

    Returns min(U_3pt_exact(t), U_L1(t)), which is guaranteed valid for all
    phi in F_{mu_eff, L} and all deterministic adversarial noise |xi_i| <= eps.
    """
    if t <= 0.0:
        return 0.0

    delta_L = L - mu_eff
    L_tilde = 0.5 * delta_L

    # 1. Level 1 symmetric 2-point bound (uses only f_plus - f_minus, noise = 2*eps/(2r))
    g_l1 = (f_plus - f_minus + 2.0 * eps) / (2.0 * r) + 0.5 * L_tilde * r
    u_l1 = g_l1 * t + 0.5 * L * (t * t)

    # 2. Exact 3-point (mu_eff, L)-PEP bound
    # Worst-case noise realization maximizing the upper bound:
    #   phi_+ = f_plus + eps, phi_- = f_minus + eps, phi_0 = f_zero - eps
    df_plus_max = (f_plus - f_zero) + 2.0 * eps
    df_minus_min = (f_zero - f_minus) - 2.0 * eps

    if t <= r:
        # Exact (mu_eff, L) interpolation on [0, r]:
        # psi(t) <= (1 - t/r) psi(0) + (t/r) psi(r)
        # => phi(t) - phi(0) <= (t/r)*(phi(r) - phi(0)) - (mu_eff/2) * t * (r - t)
        u_3pt = (t / r) * df_plus_max - 0.5 * mu_eff * t * (r - t)
    else:
        # Extrapolation t > r via exact co-coercivity bound on s_+ = psi'(r):
        #   d_+ = (phi_+ - phi_0)/r - (mu_eff/2) r
        #   d_- = (phi_0 - phi_-)/r + (mu_eff/2) r
        #   s_+ <= d_- + sqrt(2 * delta_L * r * (d_+ - d_-))   if d_+ - d_- <= delta_L*r/2
        #       <= d_+ + delta_L * r / 2                       otherwise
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
    """
    Exact 3-point 1D (mu, L)-PEP certificate with strict_nonconvex_guard.

    - If strict_nonconvex_guard=True: strictly binds mu_eff = -L, L_tilde = L (e.g. 4.0).
    - If strict_nonconvex_guard=False: starts with mu_eff = mu, L_tilde = (L-mu)/2,
      and runs an online convexity-violation detector:
        if (f_plus + f_minus - 2*f_zero + 4*eps) / r^2 < mu:
            automatically escalates to mu_eff = -L, L_tilde = L!
    - Finds the exact minimizer t_star > 0 of U_PEP3(t) subject to
      U_PEP3(t) <= delta_slack (and U_PEP3(t_star) < 0 for certified descent).
    """
    nonconvex_triggered = bool(strict_nonconvex_guard)
    if strict_nonconvex_guard:
        mu_eff = -L
    else:
        # Online convexity-violation proof: for any phi in F_{mu, L},
        # phi(+r) + phi(-r) - 2*phi(0) >= mu * r^2, so with |xi| <= eps,
        # f_plus + f_minus - 2*f_zero + 4*eps >= mu * r^2 must hold.
        curv_ub = (f_plus + f_minus - 2.0 * f_zero + 4.0 * eps) / (r * r)
        if curv_ub < mu - 1e-12:
            mu_eff = -L
            nonconvex_triggered = True
        else:
            mu_eff = mu

    delta_L = L - mu_eff
    L_tilde = 0.5 * delta_L

    # Compute exact candidate minimizers across the three smooth pieces:
    # Piece A: Level 1 quadratic on (0, inf)
    g_l1 = (f_plus - f_minus + 2.0 * eps) / (2.0 * r) + 0.5 * L_tilde * r
    candidates: List[float] = [r]
    if g_l1 < 0.0:
        candidates.append(-g_l1 / L)

    # Piece B: 3-point interpolation on (0, r]
    # u_3pt(t) = (df_plus_max / r - 0.5 * mu_eff * r) * t + 0.5 * mu_eff * t^2
    df_plus_max = (f_plus - f_zero) + 2.0 * eps
    df_minus_min = (f_zero - f_minus) - 2.0 * eps
    a_in = 0.5 * mu_eff
    b_in = df_plus_max / r - 0.5 * mu_eff * r
    if a_in > 1e-12:
        t_in = -b_in / (2.0 * a_in)
        if 0.0 < t_in <= r:
            candidates.append(t_in)
    elif b_in < 0.0:
        # Concave or linear on [0, r]: minimum on (0, r] is at t = r
        candidates.append(r)

    # Piece C: 3-point extrapolation on [r, inf)
    # u_3pt(t) = const + (mu_eff * r + s_plus_max) * dt + 0.5 * L * dt^2, dt = t - r
    d_plus = df_plus_max / r - 0.5 * mu_eff * r
    d_minus = df_minus_min / r + 0.5 * mu_eff * r
    curv_gap = max(0.0, d_plus - d_minus)
    if curv_gap <= 0.5 * delta_L * r:
        s_plus_max = d_minus + math.sqrt(2.0 * delta_L * r * curv_gap)
    else:
        s_plus_max = d_plus + 0.5 * delta_L * r

    slope_at_r = mu_eff * r + s_plus_max
    if slope_at_r < 0.0:
        dt_opt = -slope_at_r / L
        candidates.append(r + dt_opt)

    # Evaluate U_PEP3 at all exact stationary candidates and pick the best safe one
    best_t = 0.0
    best_ub = 0.0
    for t_cand in candidates:
        if t_cand <= 0.0:
            continue
        ub = _eval_pep3_upper_bound(t_cand, f_minus, f_zero, f_plus, r, eps, L, mu_eff)
        if ub <= delta_slack and ub < best_ub:
            best_ub = ub
            best_t = t_cand

    # Effective upper slope bound for reporting (min of L1 and 3-pt PEP)
    g_pep_upper = min(g_l1, d_plus, d_minus + 0.5 * delta_L * r)
    return CertificateResult(
        certified_descent=(best_ub < -1e-12 and best_t > 0.0),
        t_star=best_t,
        upper_bound_at_t_star=best_ub,
        g_upper=g_pep_upper,
        L_tilde_used=L_tilde,
        mu_eff_used=mu_eff,
        nonconvex_triggered=nonconvex_triggered,
    )


# =============================================================================
# 4. SafeSubspaceCD-v3 Reference Implementation (for Head-to-Head Benchmark)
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


def run_safe_subspace_cd_v3(
    oracle: WorstCaseAdversarialOracle,
    x0: np.ndarray,
    T: int,
    L: float,
    mu: float,
    eps: float,
    delta0: float,
    G0: float,
    f_min: Optional[float] = 0.0,
    k_stage: int = 28,
    strict_nonconvex_guard: bool = False,
    seed: int = 0,
) -> RunResult:
    """
    Faithful v3 reference (SafeSubspaceCD-v3):
    - Uses lazy antipodal two-stage mechanism even at T=64 (consumes ~39/64 queries
      in Stage 1 by probing k_stage forward directions + lazy antipodal pairs on
      top ~10 directions, starving Stage 2).
    - Mechanism 3 flaw: adds probed basis directions (not just executed step) into
      Q_cleared.
    - Uses Level 1 + legacy Level 2 chord certificate (without 3-pt PEP).
    """
    rng = np.random.default_rng(seed)
    d = len(x0)
    x_curr = x0.copy()
    f0_tilde = oracle.query(x_curr, role="center")
    f_curr_tilde = f0_tilde
    g_bound = float(G0)
    steps_taken = 0
    q_cleared = np.zeros((d, 0), dtype=np.float64)

    while oracle.queries < T:
        rem = T - oracle.queries
        if rem < 4:
            break

        if steps_taken == 0:
            delta_slack = delta0
        else:
            delta_slack = delta0 - (f_curr_tilde - f0_tilde + 2.0 * eps)
        if delta_slack <= 1e-12:
            break

        r = blind_safe_radius(delta_slack, g_bound, L)
        if r <= 1e-10:
            break

        # v3 lazy antipodal budget: k_stage forward + ~10 lazy antipodal pairs (~39 queries)
        k_use = min(k_stage, rem - 3)
        if k_use < 2:
            break

        U = sample_orthonormal_subspace(d, k_use, rng, q_cleared=q_cleared if q_cleared.shape[1] > 0 else None)
        k_eff = U.shape[1]

        # Forward probes (+r)
        f_plus = np.empty(k_eff, dtype=np.float64)
        for i in range(k_eff):
            if oracle.queries >= T:
                k_eff = i
                break
            f_plus[i] = oracle.query(x_curr + r * U[:, i], role="probe", center_x=x_curr)
        if k_eff < 1:
            break

        # v3 (mu, L) centered one-sided gradient estimate
        L_mid = 0.5 * (L + mu) if not strict_nonconvex_guard else 0.0
        g_hat = (f_plus[:k_eff] - f_curr_tilde) / r - 0.5 * L_mid * r

        # v3 lazy antipodal refinement on top ~10 directions (consumes ~39/64 queries)
        n_lazy = min(10, k_eff, max(0, T - oracle.queries - 3))
        if n_lazy > 0:
            top_idx = np.argsort(np.abs(g_hat))[-n_lazy:]
            for idx in top_idx:
                if oracle.queries >= T:
                    break
                fm = oracle.query(x_curr - r * U[:, idx], role="probe", center_x=x_curr)
                g_hat[idx] = (f_plus[idx] - fm) / (2.0 * r)

        g_vec = U[:, :k_eff] @ g_hat
        g_norm = float(np.linalg.norm(g_vec))
        if g_norm <= 1e-12:
            break
        v = -g_vec / g_norm

        # Verify along v using 2 probes (+/- r) and Level 1 / legacy Level 2
        if oracle.queries + 2 > T:
            break
        fp_v = oracle.query(x_curr + r * v, role="pep_plus", center_x=x_curr)
        fm_v = oracle.query(x_curr - r * v, role="pep_minus", center_x=x_curr)

        cert1 = certify_1d_level1(fm_v, f_curr_tilde, fp_v, r, eps, L, mu, delta_slack, strict_nonconvex_guard)
        cert2 = certify_1d_level2_chord_legacy(f_curr_tilde, fp_v, r, eps, L, mu, strict_nonconvex_guard)
        cert = cert1 if (cert1.upper_bound_at_t_star <= cert2.upper_bound_at_t_star) else cert2

        # v3 Mechanism 3 flaw: adds multiple probed directions (even on stall!)
        n_add = min(4, k_eff, d - q_cleared.shape[1])
        if n_add > 0:
            q_cleared = np.hstack([q_cleared, U[:, :n_add]])

        if cert.certified_descent and cert.t_star > 0.0:
            x_new = x_curr + cert.t_star * v
            if oracle.queries < T:
                f_new_tilde = oracle.query(x_new, role="center")
            else:
                f_new_tilde = f_curr_tilde + cert.upper_bound_at_t_star
            x_curr = x_new
            f_curr_tilde = f_new_tilde
            steps_taken += 1
            g_cand = g_bound + L * cert.t_star
            if f_min is not None:
                g_from_f = math.sqrt(max(0.0, 2.0 * L * max(0.0, f_curr_tilde + eps - f_min)))
                g_bound = min(g_cand, g_from_f)
            else:
                g_bound = g_cand

    residual = (oracle.best_true_f - (f_min or 0.0)) / max(1e-12, oracle.f0_true - (f_min or 0.0))
    return RunResult(
        final_x=oracle.best_x.copy(),
        best_true_f=oracle.best_true_f,
        residual=residual,
        stalled=(steps_taken == 0),
        queries_used=oracle.queries,
        violations=oracle.violations,
        steps_taken=steps_taken,
        q_cleared_dim=q_cleared.shape[1],
    )


# =============================================================================
# 5. SafeSubspaceCD-v4.1 (Fixed Core Algorithm)
# =============================================================================

def _append_cleared_direction(q_cleared: np.ndarray, d_step: np.ndarray) -> np.ndarray:
    """
    Mechanism 3 fix: append ONLY the unit direction of an actually executed step
    to Q_cleared via Gram-Schmidt orthonormalization.
    """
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
    """
    SafeSubspaceCD-v4.1 implementing all three reviewer Must-Fix items:
      1. Budget strategy:
         - mode='compact_antipodal': single compact antipodal block (k in 24..28)
           at T=64; two-stage adaptive compact antipodal at T>=128.
         - mode='regular_simplex': Haar-rotated regular simplex blocks (k+1 queries
           per block), allowing two full stages even at T=64.
         - mode='adaptive': selects single compact antipodal (k=k_compact) for T<128
           and two-stage adaptive compact antipodal for T>=128.
      2. Mechanism 3 fix: Q_cleared records ONLY actually executed step directions.
         No 17-point spike phase recovery.
      3. Exact 3-point 1D (mu, L)-PEP certificate with strict_nonconvex_guard
         strictly bound to L_tilde (nonconvex -> L_tilde = L = 4.0).
    """
    rng = np.random.default_rng(seed)
    d = len(x0)
    x_curr = x0.copy()
    f0_tilde = oracle.query(x_curr, role="center")
    f_curr_tilde = f0_tilde
    g_bound = float(G0)
    steps_taken = 0
    q_cleared = np.zeros((d, 0), dtype=np.float64)
    active_nonconvex_guard = bool(strict_nonconvex_guard)

    # Determine stage plan based on T and mode
    if mode == "regular_simplex":
        use_simplex = True
        max_stages = 2 if T < 128 else max(2, T // 34)
    elif mode in ("compact_antipodal", "adaptive"):
        use_simplex = False
        # Strictly restrict two-stage adaptive strategy to T >= 128
        max_stages = 1 if T < 128 else max(2, T // 60)
    else:
        raise ValueError(f"Unknown mode: {mode}")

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

        r = blind_safe_radius(delta_slack, g_bound, L)
        if r <= 1e-10:
            break

        # Reserve 3 queries for 1D 3-point PEP verification (+r, -r) + new center eval
        # (and optional 1D safe refinement if extra budget remains in single-stage T=64)
        reserve = 3
        if not use_simplex:
            if T < 128:
                # Single compact antipodal block: k in [24, 28]
                k_target = int(np.clip(k_compact, 24, 28))
                k_use = min(k_target, (rem - reserve) // 2)
            else:
                # Two-stage adaptive at T >= 128: split evenly across remaining stages
                stages_left = max_stages - stage
                stage_budget = rem // stages_left
                k_use = min(28, max(8, (stage_budget - reserve) // 2))
        else:
            # Regular simplex uses k+1 queries per stage
            stages_left = max_stages - stage
            stage_budget = rem // stages_left
            k_use = min(28, max(4, stage_budget - reserve - 1))

        if k_use < 2:
            break

        U = sample_orthonormal_subspace(
            d, k_use, rng, q_cleared=q_cleared if q_cleared.shape[1] > 0 else None
        )
        k_eff = U.shape[1]

        if not use_simplex:
            # Compact antipodal block: exact zero quadratic curvature bias
            g_hat = np.zeros(k_eff, dtype=np.float64)
            actual_k = 0
            for i in range(k_eff):
                if oracle.queries + 2 > T - 2:
                    break
                fp = oracle.query(x_curr + r * U[:, i], role="probe", center_x=x_curr)
                fm = oracle.query(x_curr - r * U[:, i], role="probe", center_x=x_curr)
                g_hat[i] = (fp - fm) / (2.0 * r)
                # Online convexity-violation check on every antipodal pair
                if not active_nonconvex_guard:
                    curv_ub = (fp + fm - 2.0 * f_curr_tilde + 4.0 * eps) / (r * r)
                    if curv_ub < mu - 1e-12:
                        active_nonconvex_guard = True
                actual_k += 1
            if actual_k == 0:
                break
            g_vec = U[:, :actual_k] @ g_hat[:actual_k]
        else:
            # Haar-rotated regular simplex: k_eff + 1 queries
            V = regular_simplex_vertices(k_eff, rng)  # shape (k_eff, k_eff + 1)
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
            # Simplex gradient estimator: (k / ((k+1)*r)) * sum_j f(x + r v_j) v_j
            g_sub = (k_eff / ((k_eff + 1.0) * r)) * (V @ f_vals)
            g_vec = U @ g_sub

        g_norm = float(np.linalg.norm(g_vec))
        if g_norm <= 1e-12:
            continue
        v = -g_vec / g_norm

        # Exact 3-point 1D (mu, L)-PEP verification along candidate descent direction v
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
            # Mechanism 3 fix: ONLY add the actually executed unit step direction!
            q_cleared = _append_cleared_direction(q_cleared, v)

            g_cand = g_bound + L * cert.t_star
            if f_min is not None:
                g_from_f = math.sqrt(max(0.0, 2.0 * L * max(0.0, f_curr_tilde + eps - f_min)))
                g_bound = min(g_cand, g_from_f)
            else:
                g_bound = g_cand

            # Optional 1D safe line-search continuation along v if we are on the
            # final stage and still have >= 3 queries left (e.g., compact k=26 at T=64)
            while stage == max_stages - 1 and (T - oracle.queries) >= 3:
                delta_slack_ext = delta0 - (f_curr_tilde - f0_tilde + 2.0 * eps)
                if delta_slack_ext <= 1e-12:
                    break
                r_ext = blind_safe_radius(delta_slack_ext, g_bound, L)
                if r_ext <= 1e-10:
                    break
                fp_e = oracle.query(x_curr + r_ext * v, role="pep_plus", center_x=x_curr)
                fm_e = oracle.query(x_curr - r_ext * v, role="pep_minus", center_x=x_curr)
                cert_e = certify_1d_pep3(
                    f_minus=fm_e,
                    f_zero=f_curr_tilde,
                    f_plus=fp_e,
                    r=r_ext,
                    eps=eps,
                    L=L,
                    mu=mu,
                    delta_slack=delta_slack_ext,
                    strict_nonconvex_guard=active_nonconvex_guard,
                )
                if cert_e.nonconvex_triggered:
                    active_nonconvex_guard = True
                if cert_e.certified_descent and cert_e.t_star > 0.0:
                    x_curr = x_curr + cert_e.t_star * v
                    f_curr_tilde = oracle.query(x_curr, role="center")
                    steps_taken += 1
                    g_cand = g_bound + L * cert_e.t_star
                    if f_min is not None:
                        g_from_f = math.sqrt(max(0.0, 2.0 * L * max(0.0, f_curr_tilde + eps - f_min)))
                        g_bound = min(g_cand, g_from_f)
                    else:
                        g_bound = g_cand
                else:
                    break

    residual = (oracle.best_true_f - (f_min or 0.0)) / max(1e-12, oracle.f0_true - (f_min or 0.0))
    return RunResult(
        final_x=oracle.best_x.copy(),
        best_true_f=oracle.best_true_f,
        residual=residual,
        stalled=(steps_taken == 0),
        queries_used=oracle.queries,
        violations=oracle.violations,
        steps_taken=steps_taken,
        q_cleared_dim=q_cleared.shape[1],
    )
