"""Safe Zeroth-Order Optimization (v2): Reconstructed Algorithms & Oracles.

Implements:
1. Four 4-smooth benchmark objectives with exact initial gap scaling (Delta0):
   - quad_iso: isotropic quadratic H = I
   - quad_geom: geometric spectrum quadratic lambda_i in [1, 4]
   - quad_hard4: worst-case spectrum (1 along x*, 4 orthogonal)
   - nonquad_odd4: globally 4-smooth, tightly touching L=4 with genuine
     3rd-order asymmetric odd remainder in every coordinate
2. Oracles:
   - WorstCaseAdversarialOracle: true adaptive anti-gradient worst-case noise
     (+eps on descent side, -eps on ascent side and origin)
   - RandomNoiseOracle: independent random +-eps (auxiliary diagnostic only)
3. Exact Variational 2-Point L-Smooth Ray Certificate (0.0% safety violation
   for any L-smooth function, without convexity or C^3 assumptions).
4. Three algorithms under strict query budget T=64:
   - fixed_batch_ls (FixedBatch-LS)
   - sec31_baseline (Sec31)
   - safe_adaptive_cd_v2 (SafeAdaptiveCD-v2)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Benchmark Objectives (all strictly L-smooth with L = 4.0, f(x*) = 0)
# ---------------------------------------------------------------------------

class BaseObjective:
    name: str
    d: int
    L: float = 4.0
    f_star: float = 0.0
    x_star: np.ndarray

    def f(self, x: np.ndarray) -> float:
        raise NotImplementedError

    def grad(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class QuadraticObjective(BaseObjective):
    def __init__(self, eigs: np.ndarray, x_star: np.ndarray, name: str):
        self.eigs = np.asarray(eigs, dtype=np.float64)
        self.x_star = np.asarray(x_star, dtype=np.float64)
        self.d = len(self.eigs)
        self.name = name
        self.L = 4.0
        self.f_star = 0.0

    def f(self, x: np.ndarray) -> float:
        diff = x - self.x_star
        return 0.5 * float(np.sum(self.eigs * diff * diff))

    def grad(self, x: np.ndarray) -> np.ndarray:
        return self.eigs * (x - self.x_star)


class NonQuadOdd4Objective(BaseObjective):
    """Globally 4-smooth non-quadratic with genuine 3rd-order odd remainder.

    In each coordinate j:
        psi_j(z) = 0.5 * c_j * z^2 + (alpha_j / w^2) * (w*z - arctan(w*z))
    where z = x_j - x*_j.
    Derivatives:
        psi_j'(z)   = c_j * z + (alpha_j / w) * ((w*z)^2 / (1 + (w*z)^2))
        psi_j''(z)  = c_j + alpha_j * (2*w*z / (1 + (w*z)^2)^2)
        psi_j'''(0) = 2 * alpha_j * w  (!= 0, genuine 3rd-order odd term)

    Since max_{t in R} |2t / (1 + t^2)^2| = M = 3*sqrt(3)/8 at t = +-1/sqrt(3),
    setting alpha_j = (4.0 - c_j) / M guarantees:
        sup_{x in R^d} ||Hess f(x)||_2 == 4.0  (tightly touches L=4 boundary)
        inf_{x in R^d} lambda_min(Hess f(x)) == 2*min(c_j) - 4.0 > 0.
    """

    def __init__(
        self,
        d: int,
        delta0: float,
        rng: np.random.Generator,
        w: float = 3.0,
    ):
        self.name = "nonquad_odd4"
        self.d = d
        self.L = 4.0
        self.f_star = 0.0
        self.w = float(w)
        m_const = 3.0 * np.sqrt(3.0) / 8.0
        # c_j in [2.2, 2.8] => Hess eigenvalues strictly in [0.4, 4.0],
        # hitting 4.0 exactly at z_j = +1 / (w * sqrt(3)) ~ 0.19245.
        self.c_j = np.geomspace(2.2, 2.8, d)
        self.alpha_j = (4.0 - self.c_j) / m_const

        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        # Bisection on scalar radius so f(0) == delta0 to machine precision
        lo, hi = 0.0, 2.5
        self.x_star = np.zeros(d)
        while True:
            self.x_star = hi * u
            if self.f(np.zeros(d)) >= delta0:
                break
            hi *= 2.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            self.x_star = mid * u
            if self.f(np.zeros(d)) < delta0:
                lo = mid
            else:
                hi = mid
        self.x_star = 0.5 * (lo + hi) * u

    def f(self, x: np.ndarray) -> float:
        z = x - self.x_star
        wz = self.w * z
        val = (
            0.5 * self.c_j * (z * z)
            + (self.alpha_j / (self.w * self.w)) * (wz - np.arctan(wz))
        )
        return float(np.sum(val))

    def grad(self, x: np.ndarray) -> np.ndarray:
        z = x - self.x_star
        wz = self.w * z
        wz2 = wz * wz
        return self.c_j * z + (self.alpha_j / self.w) * (wz2 / (1.0 + wz2))

    def hess_diag(self, x: np.ndarray) -> np.ndarray:
        z = x - self.x_star
        wz = self.w * z
        return self.c_j + self.alpha_j * (2.0 * wz / ((1.0 + wz * wz) ** 2))


def make_objective(
    kind: str,
    d: int,
    delta0: float,
    rng: np.random.Generator,
) -> BaseObjective:
    if kind == "quad_iso":
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        eigs = np.ones(d, dtype=np.float64)
        x_star = np.sqrt(2.0 * delta0) * u
        return QuadraticObjective(eigs, x_star, "quad_iso")
    if kind == "quad_geom":
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        eigs = np.geomspace(1.0, 4.0, d)
        denom = float(np.sum(eigs * u * u))
        x_star = np.sqrt(2.0 * delta0 / denom) * u
        return QuadraticObjective(eigs, x_star, "quad_geom")
    if kind == "quad_hard4":
        # Eigenvalue 1 along x* direction, 4 along all orthogonal directions
        eigs = np.full(d, 4.0, dtype=np.float64)
        eigs[0] = 1.0
        x_star = np.zeros(d, dtype=np.float64)
        x_star[0] = np.sqrt(2.0 * delta0)
        return QuadraticObjective(eigs, x_star, "quad_hard4")
    if kind == "nonquad_odd4":
        return NonQuadOdd4Objective(d, delta0, rng, w=3.0)
    raise ValueError(f"Unknown objective kind: {kind}")


# ---------------------------------------------------------------------------
# Oracles: True Adaptive Worst-Case Adversary & Auxiliary Random Noise
# ---------------------------------------------------------------------------

class WorstCaseAdversarialOracle:
    """True adaptive worst-case adversarial oracle with |eta| <= eps.

    Relative to the current safe reference iterate x_ref (updated whenever
    an algorithm commits to a new safe iterate):
      - At x_ref (origin / baseline): injects -eps (makes baseline look low)
      - On descent half-space (<grad(x_ref), x - x_ref> < 0): injects +eps
        (hides descent on both probes and verification points)
      - On ascent half-space (<grad(x_ref), x - x_ref> >= 0): injects -eps
        (shrinks central-difference slopes toward 0 by full eps/h)
    """

    def __init__(self, obj: BaseObjective, eps: float, budget: int = 64):
        self.obj = obj
        self.eps = float(eps)
        self.budget = int(budget)
        self.calls = 0
        self.x_ref = np.zeros(obj.d, dtype=np.float64)
        self.g_ref = obj.grad(self.x_ref)

    def set_reference(self, x_ref: np.ndarray) -> None:
        self.x_ref = np.asarray(x_ref, dtype=np.float64).copy()
        self.g_ref = self.obj.grad(self.x_ref)

    def query(self, x: np.ndarray) -> float:
        if self.calls >= self.budget:
            raise RuntimeError(f"Oracle budget {self.budget} exceeded")
        self.calls += 1
        val = self.obj.f(x)
        diff = x - self.x_ref
        if float(np.linalg.norm(diff)) < 1e-14:
            eta = -self.eps
        else:
            dot = float(np.dot(self.g_ref, diff))
            eta = +self.eps if dot < 0.0 else -self.eps
        return val + eta


class RandomNoiseOracle:
    """Auxiliary independent random +-eps oracle (for historical comparison)."""

    def __init__(
        self,
        obj: BaseObjective,
        eps: float,
        budget: int = 64,
        rng: Optional[np.random.Generator] = None,
    ):
        self.obj = obj
        self.eps = float(eps)
        self.budget = int(budget)
        self.calls = 0
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def set_reference(self, x_ref: np.ndarray) -> None:
        pass

    def query(self, x: np.ndarray) -> float:
        if self.calls >= self.budget:
            raise RuntimeError(f"Oracle budget {self.budget} exceeded")
        self.calls += 1
        val = self.obj.f(x)
        eta = self.eps if self.rng.random() < 0.5 else -self.eps
        return val + eta


# ---------------------------------------------------------------------------
# Exact Variational 2-Point L-Smooth Ray Certificate
# ---------------------------------------------------------------------------

def eval_variational_ray_certificate(
    y_minus: float,
    y_plus: float,
    a: float,
    b: float,
    eps: float,
    L: float,
    h_est: Optional[float] = None,
    n_grid: int = 240,
) -> Tuple[bool, float, float]:
    """Exact variational L-smooth ray certificate (zero convexity assumed).

    Theorem (proven via integration by parts):
    For ANY L-smooth phi(t) = f(x + t*v) with ||v||=1, a >= 0, b > 0, and
    noisy observations y_minus = phi(-a) + eta_-, y_plus = phi(b) + eta_+
    with |eta_+-| <= eps, let D_cert = (y_minus - y_plus) - 2*eps.
    Then for every alpha in (0, b]:
        phi(alpha) - phi(0) <= U_var(alpha), where
        U_var(alpha) = -(alpha / (a + b)) * D_cert
                       + (L / 2) * alpha * (a^2 + (b - alpha)^2) / (a + b - alpha).

    Additionally, the Taylor slope lower bound
        s_taylor = D_cert / (a + b) - (L / 2) * (a^2 + b^2) / (a + b)
    gives phi(alpha) - phi(0) <= -s_taylor * alpha + (L / 2) * alpha^2
    for all alpha > 0 (including alpha > b).

    Any alpha with U(alpha) <= -1e-12 is strictly guaranteed safe:
        f(x + alpha * v) <= f(x)  with 0.0% violation.

    Among all strictly certified-safe alphas, if h_est is provided we select
    the safe alpha closest to the estimated Newton step (clamped to the
    certified safe set); otherwise we pick argmin U(alpha).
    """
    d_cert = (y_minus - y_plus) - 2.0 * eps
    if d_cert <= 0.0 or b <= 0.0 or (a + b) <= 0.0:
        return False, 0.0, 0.0

    # 1. Evaluate exact variational bound on (0, b]
    alphas = np.linspace(1e-4 * b, b, n_grid)
    u_var = (
        -(alphas / (a + b)) * d_cert
        + 0.5 * L * alphas * (a * a + (b - alphas) ** 2) / (a + b - alphas)
    )
    safe_mask = u_var <= -1e-12

    # 2. Evaluate Taylor slope bound (allows alpha > b when slope is strong)
    s_taylor = (d_cert / (a + b)) - 0.5 * L * (a * a + b * b) / (a + b)
    tay_alphas = np.array([], dtype=np.float64)
    tay_u = np.array([], dtype=np.float64)
    if s_taylor > 0.0:
        alpha_tay_max = 2.0 * s_taylor / L
        if alpha_tay_max > b:
            tay_alphas = np.linspace(b, alpha_tay_max * (1.0 - 1e-4), 80)
            tay_u = -s_taylor * tay_alphas + 0.5 * L * (tay_alphas ** 2)

    all_safe_alphas = []
    all_safe_u = []
    if np.any(safe_mask):
        all_safe_alphas.append(alphas[safe_mask])
        all_safe_u.append(u_var[safe_mask])
    if len(tay_alphas) > 0:
        t_mask = tay_u <= -1e-12
        if np.any(t_mask):
            all_safe_alphas.append(tay_alphas[t_mask])
            all_safe_u.append(tay_u[t_mask])

    if not all_safe_alphas:
        return False, 0.0, 0.0

    safe_alphas = np.concatenate(all_safe_alphas)
    safe_u = np.concatenate(all_safe_u)

    # Default safest step minimizes worst-case upper bound U(alpha)
    idx_min = int(np.argmin(safe_u))
    alpha_min_u = float(safe_alphas[idx_min])
    best_u = float(safe_u[idx_min])

    if h_est is None or h_est <= 0.0:
        return True, alpha_min_u, best_u

    # Newton-guided selection strictly inside the certified-safe set:
    # Estimate local slope from (y_minus - y_plus)/(a+b) + curvature correction
    obs_slope = (y_minus - y_plus) / (a + b) + 0.5 * h_est * (b - a)
    target_alpha = max(obs_slope, 0.0) / max(h_est, 0.5)
    # Only move from alpha_min_u toward target_alpha within safe_alphas
    alpha_lo = float(np.min(safe_alphas))
    alpha_hi = float(np.max(safe_alphas))
    chosen = float(np.clip(target_alpha, max(alpha_lo, alpha_min_u), alpha_hi))
    # Snap to nearest verified grid point in safe_alphas
    snap_idx = int(np.argmin(np.abs(safe_alphas - chosen)))
    return True, float(safe_alphas[snap_idx]), float(safe_u[snap_idx])


def choose_asymmetric_ray_radii(
    h_est: float,
    s_est: float,
    eps: float,
    L: float,
) -> Tuple[float, float]:
    """Select (a, b) for 2-point asymmetric ray certification (-a*v, +b*v).

    Uses estimated directional curvature h_est and slope s_est to pick (a, b)
    maximizing expected descent inside the worst-case (4*eps) certified set,
    falling back to the (a, b) with minimum required slope s_req.
    """
    a_grid = np.array(
        [0.005, 0.012, 0.025, 0.042, 0.065, 0.095, 0.125, 0.16, 0.20],
        dtype=np.float64,
    )
    b_grid = np.array(
        [0.010, 0.018, 0.028, 0.042, 0.062, 0.088, 0.115, 0.145],
        dtype=np.float64,
    )
    best_desc = 0.0
    r_sym = float(np.sqrt(4.0 * eps / L))
    best_ab = (r_sym, r_sym)
    best_s_req = 1e9
    best_ab_minreq = best_ab

    for a in a_grid:
        for b in b_grid:
            ab = a + b
            alphas = np.linspace(0.05 * b, b, 24)
            pen_factor = 0.5 * L * (a * a + (b - alphas) ** 2) / (ab - alphas)
            # Minimum slope s required under worst-case 4*eps noise
            s_req_arr = (
                0.5 * h_est * (b * b - a * a) + 4.0 * eps + ab * pen_factor
            ) / ab
            s_req = float(np.min(s_req_arr))
            if s_req < best_s_req:
                best_s_req = s_req
                best_ab_minreq = (float(a), float(b))

            d_wc = s_est * ab - 0.5 * h_est * (b * b - a * a) - 4.0 * eps
            if d_wc <= 0.0:
                continue
            u_arr = -(alphas / ab) * d_wc + alphas * pen_factor
            safe = u_arr < -1e-9
            if not np.any(safe):
                continue
            safe_al = alphas[safe]
            # Expected quadratic descent under h_est at best safe alpha
            desc_arr = s_est * safe_al - 0.5 * h_est * (safe_al ** 2)
            max_desc = float(np.max(desc_arr))
            if max_desc > best_desc:
                best_desc = max_desc
                best_ab = (float(a), float(b))

    return best_ab if best_desc > 0.0 else best_ab_minreq


# ---------------------------------------------------------------------------
# Algorithm (a): FixedBatch-LS (Solid Baseline replacing strawman)
# ---------------------------------------------------------------------------

def fixed_batch_ls(
    oracle: WorstCaseAdversarialOracle,
    d: int,
    L: float,
    rng: np.random.Generator,
    h: float = 0.08,
) -> np.ndarray:
    """Single-batch orthonormal probes + minimum-norm LS gradient + safe gate.

    Budget allocation for T=64:
      - 1 query at x0 = 0 (y0)
      - k = T - 2 = 62 orthonormal one-sided probes at x0 + h*u_i
      - Minimum-norm least-squares gradient reconstruction:
            g_hat = U (U^T U)^{-1} ((y - y0) / h) = U ((y - y0) / h)
      - 1 verification query at x_cand = -alpha * g_hat / ||g_hat||
        with exact safe value gate: accept iff y_cand + 2*eps <= y0.
    """
    x0 = np.zeros(d, dtype=np.float64)
    y0 = oracle.query(x0)

    k = oracle.budget - oracle.calls - 1
    if k <= 0:
        return x0

    # Orthonormal probe matrix U (d x k)
    raw = rng.normal(size=(d, k))
    u_mat, _ = np.linalg.qr(raw)
    diffs = np.zeros(k, dtype=np.float64)
    for i in range(k):
        yi = oracle.query(x0 + h * u_mat[:, i])
        diffs[i] = (yi - y0) / h

    # Minimum-norm LS solution for U^T g = diffs (since U^T U = I_k)
    g_ls = u_mat @ diffs
    ng = float(np.linalg.norm(g_ls))
    if ng < 1e-12:
        return x0

    v = -g_ls / ng
    # Conservative L-smooth step size based on reconstructed gradient norm
    step = ng / L
    x_cand = x0 + step * v
    y_cand = oracle.query(x_cand)
    if y_cand + 2.0 * oracle.eps <= y0:
        return x_cand
    return x0


# ---------------------------------------------------------------------------
# Algorithm (b): Sec31 (Original Repository Strong Baseline)
# ---------------------------------------------------------------------------

def sec31_baseline(
    oracle: WorstCaseAdversarialOracle,
    d: int,
    L: float,
    rng: np.random.Generator,
    h: float = 0.20,
    r: Optional[float] = None,
) -> np.ndarray:
    """Original Sec31 baseline: 31 central-difference pairs + 2-point ray cert.

    Budget allocation for T=64:
      - 31 orthonormal central-difference pairs (62 queries) at +-h*u_i
      - 2 symmetric ray queries at +-r*v along v = -g_hat / ||g_hat||
      - Standard 1D Taylor slope lower bound certificate:
            s_lb = (y_minus - y_plus) / (2*r) - eps / r - L * r / 2
        Commit x = (s_lb / L) * v iff s_lb > 0 (provably 0.0% violation).
    """
    x0 = np.zeros(d, dtype=np.float64)
    k = (oracle.budget - 2) // 2  # 31 for T=64
    if r is None:
        # Optimal radius minimizing worst-case threshold L*r/2 + 2*eps/r
        r = float(np.sqrt(4.0 * oracle.eps / L))

    raw = rng.normal(size=(d, k))
    u_mat, _ = np.linalg.qr(raw)
    g_hat = np.zeros(d, dtype=np.float64)
    for i in range(k):
        u = u_mat[:, i]
        yp = oracle.query(x0 + h * u)
        ym = oracle.query(x0 - h * u)
        g_hat += ((yp - ym) / (2.0 * h)) * u

    ng = float(np.linalg.norm(g_hat))
    if ng < 1e-12:
        return x0

    v = -g_hat / ng
    yp = oracle.query(x0 + r * v)
    ym = oracle.query(x0 - r * v)
    s_hat = (ym - yp) / (2.0 * r)
    s_lb = s_hat - (oracle.eps / r) - 0.5 * L * r
    if s_lb > 0.0:
        return x0 + (s_lb / L) * v
    return x0


# ---------------------------------------------------------------------------
# Algorithm (c): SafeAdaptiveCD-v2 (Reconstructed 2-Stage Adaptive Algorithm)
# ---------------------------------------------------------------------------

def safe_adaptive_cd_v2(
    oracle: WorstCaseAdversarialOracle,
    d: int,
    L: float,
    rng: np.random.Generator,
    h: float = 0.20,
    k1: int = 15,
) -> np.ndarray:
    """Two-stage adaptive safe central-difference optimization (v2).

    Key innovations over Sec31:
      1. 1 baseline query at x0 unlocks per-direction curvature estimates
         lambda_i = (y_i^+ + y_i^- - 2*y0) / h^2 from the exact same central
         difference probe pairs (zero extra probe cost).
      2. Exact Variational 2-Point L-Smooth Ray Certificate (no convexity
         assumed) with curvature-adaptive asymmetric probe radii (-a*v, +b*v)
         and Newton-guided step selection strictly inside the certified set.
      3. Two-stage adaptive budget allocation (T=64):
         - Stage 1: k1=15 central-diff pairs + 2-point adaptive ray cert.
         - Branch A (Stage 1 certified -> moved to x1 with f(x1) < f(0)):
           re-center at x1, query y(x1), run k2=14 fresh central-diff pairs
           + 2nd adaptive ray cert (transitivity guarantees f(x2) <= f(0)).
         - Branch B (Stage 1 not certified -> still at x0):
           orthogonally augment with k2=14 new directions perp to Stage 1
           (combining all 29 orthogonal directions), re-estimate curvature,
           and run a refined adaptive ray cert from x0.
    """
    x = np.zeros(d, dtype=np.float64)
    y0 = oracle.query(x)  # 1 query

    # Stage 1: k1 orthonormal central-difference pairs
    raw1 = rng.normal(size=(d, k1))
    u1, _ = np.linalg.qr(raw1)
    g_hat = np.zeros(d, dtype=np.float64)
    g_comp = np.zeros(k1, dtype=np.float64)
    c_comp = np.zeros(k1, dtype=np.float64)

    for i in range(k1):
        u = u1[:, i]
        yp = oracle.query(x + h * u)
        ym = oracle.query(x - h * u)
        gi = (yp - ym) / (2.0 * h)
        g_comp[i] = gi
        c_comp[i] = float(np.clip((yp + ym - 2.0 * y0) / (h * h), 0.5, L))
        g_hat += gi * u

    ng = float(np.linalg.norm(g_hat))
    moved_stage1 = False
    if ng > 1e-12:
        v1 = -g_hat / ng
        w1 = g_comp * g_comp
        h_est1 = float(np.sum(w1 * c_comp) / (np.sum(w1) + 1e-12))
        a1, b1 = choose_asymmetric_ray_radii(h_est1, ng, oracle.eps, L)
        yp = oracle.query(x + b1 * v1)
        ym = oracle.query(x - a1 * v1)
        cert1, alpha1, _ = eval_variational_ray_certificate(
            ym, yp, a1, b1, oracle.eps, L, h_est=h_est1
        )
        if cert1:
            x = x + alpha1 * v1
            oracle.set_reference(x)
            moved_stage1 = True

    # Stage 2: adaptive branching
    if moved_stage1:
        # Branch A: second certified descent step from x1
        if oracle.budget - oracle.calls < 5:
            return x
        y_cur = oracle.query(x)
        k2 = (oracle.budget - oracle.calls - 2) // 2
        if k2 >= 1:
            raw2 = rng.normal(size=(d, k2))
            u2, _ = np.linalg.qr(raw2)
            g2 = np.zeros(d, dtype=np.float64)
            g2_c = np.zeros(k2, dtype=np.float64)
            c2_c = np.zeros(k2, dtype=np.float64)
            for i in range(k2):
                u = u2[:, i]
                yp = oracle.query(x + h * u)
                ym = oracle.query(x - h * u)
                gi = (yp - ym) / (2.0 * h)
                g2_c[i] = gi
                c2_c[i] = float(
                    np.clip((yp + ym - 2.0 * y_cur) / (h * h), 0.5, L)
                )
                g2 += gi * u
            ng2 = float(np.linalg.norm(g2))
            if ng2 > 1e-12:
                v2 = -g2 / ng2
                w2 = g2_c * g2_c
                h_est2 = float(np.sum(w2 * c2_c) / (np.sum(w2) + 1e-12))
                a2, b2 = choose_asymmetric_ray_radii(
                    h_est2, ng2, oracle.eps, L
                )
                yp = oracle.query(x + b2 * v2)
                ym = oracle.query(x - a2 * v2)
                cert2, alpha2, _ = eval_variational_ray_certificate(
                    ym, yp, a2, b2, oracle.eps, L, h_est=h_est2
                )
                if cert2:
                    x = x + alpha2 * v2
    else:
        # Branch B: orthogonal subspace augmentation around x0
        k2 = (oracle.budget - oracle.calls - 2) // 2
        if k2 >= 1:
            raw2 = rng.normal(size=(d, k2))
            raw2 = raw2 - u1 @ (u1.T @ raw2)
            u2, _ = np.linalg.qr(raw2)
            g2_c = np.zeros(k2, dtype=np.float64)
            c2_c = np.zeros(k2, dtype=np.float64)
            for i in range(k2):
                u = u2[:, i]
                yp = oracle.query(x + h * u)
                ym = oracle.query(x - h * u)
                gi = (yp - ym) / (2.0 * h)
                g2_c[i] = gi
                c2_c[i] = float(
                    np.clip((yp + ym - 2.0 * y0) / (h * h), 0.5, L)
                )
                g_hat += gi * u
            all_g = np.concatenate([g_comp, g2_c])
            all_c = np.concatenate([c_comp, c2_c])
            ng_aug = float(np.linalg.norm(g_hat))
            if ng_aug > 1e-12:
                v_aug = -g_hat / ng_aug
                w_aug = all_g * all_g
                h_est_aug = float(
                    np.sum(w_aug * all_c) / (np.sum(w_aug) + 1e-12)
                )
                a2, b2 = choose_asymmetric_ray_radii(
                    h_est_aug, ng_aug, oracle.eps, L
                )
                yp = oracle.query(x + b2 * v_aug)
                ym = oracle.query(x - a2 * v_aug)
                cert2, alpha2, _ = eval_variational_ray_certificate(
                    ym, yp, a2, b2, oracle.eps, L, h_est=h_est_aug
                )
                if cert2:
                    x = x + alpha2 * v_aug

    return x
