"""Safe Zeroth-Order Optimization (v3): Multi-Ray / Subspace-Aggregated
Variational Safety Certificate & Orthogonal Simplex Aggregation.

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
3. Exact Safety Certificates (0.0% safety violation for ANY L-smooth function,
   without convexity or C^3 assumptions):
   - eval_variational_ray_certificate: exact variational 2-point L-smooth ray
     certificate (v2)
   - eval_subspace_cd_certificate: zero-extra-query multi-ray Cauchy-Schwarz
     soft-thresholded L-smooth certificate from k orthonormal CD pairs (v3)
   - eval_subspace_simplex_certificate: zero-extra-query multi-chunk orthogonal
     regular-simplex Cauchy-Schwarz L-smooth certificate (v3)
4. Four algorithms under strict query budget T (default T=64):
   - fixed_batch_ls (FixedBatch-LS)
   - sec31_baseline (Sec31)
   - safe_adaptive_cd_v2 (SafeAdaptiveCD-v2)
   - safe_subspace_cd_v3 (SafeSubspaceCD-v3)
"""

from __future__ import annotations

from typing import List, Optional, Tuple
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
        self.c_j = np.geomspace(2.2, 2.8, d)
        self.alpha_j = (4.0 - self.c_j) / m_const

        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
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
# Exact L-Smooth Safety Certificates (Zero Convexity / C^3 Assumed)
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
    """Exact variational L-smooth 2-point ray certificate (zero convexity).

    For ANY L-smooth phi(t) = f(x + t*v) with ||v||=1, a >= 0, b > 0, and
    noisy observations y_minus = phi(-a) + eta_-, y_plus = phi(b) + eta_+
    with |eta_+-| <= eps, let D_cert = (y_minus - y_plus) - 2*eps.
    Then for every alpha in (0, b]:
        phi(alpha) - phi(0) <= U_var(alpha), where
        U_var(alpha) = -(alpha / (a + b)) * D_cert
                       + (L / 2) * alpha * (a^2 + (b - alpha)^2) / (a + b - alpha).
    """
    d_cert = (y_minus - y_plus) - 2.0 * eps
    if d_cert <= 0.0 or b <= 0.0 or (a + b) <= 0.0:
        return False, 0.0, 0.0

    alphas = np.linspace(1e-4 * b, b, n_grid)
    u_var = (
        -(alphas / (a + b)) * d_cert
        + 0.5 * L * alphas * (a * a + (b - alphas) ** 2) / (a + b - alphas)
    )
    safe_mask = u_var <= -1e-12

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

    idx_min = int(np.argmin(safe_u))
    alpha_min_u = float(safe_alphas[idx_min])
    best_u = float(safe_u[idx_min])

    if h_est is None or h_est <= 0.0:
        return True, alpha_min_u, best_u

    obs_slope = (y_minus - y_plus) / (a + b) + 0.5 * h_est * (b - a)
    target_alpha = max(obs_slope, 0.0) / max(h_est, 0.5)
    alpha_lo = float(np.min(safe_alphas))
    alpha_hi = float(np.max(safe_alphas))
    chosen = float(np.clip(target_alpha, max(alpha_lo, alpha_min_u), alpha_hi))
    snap_idx = int(np.argmin(np.abs(safe_alphas - chosen)))
    return True, float(safe_alphas[snap_idx]), float(safe_u[snap_idx])


def eval_subspace_cd_certificate(
    u_mat: np.ndarray,
    g_comp: np.ndarray,
    h_vec: np.ndarray,
    eps: float,
    L: float,
) -> Tuple[bool, np.ndarray, float, float]:
    """Exact zero-extra-query multi-ray Cauchy-Schwarz CD safety certificate.

    Given k orthonormal directions u_1,...,u_k (columns of u_mat, U^T U = I_k)
    and central-difference estimates g_hat_i = (y_i^+ - y_i^-) / (2*h_i) with
    |eta_i^+-| <= eps, L-smoothness guarantees:
        |g_hat_i - <nabla f(x), u_i>| <= delta_i := (L / 2) * h_i + eps / h_i.

    For any unit vector v = -sum_i w_i u_i (||w||_2 = 1), the exact worst-case
    lower bound on -<nabla f(x), v> is maximized by soft-thresholding:
        r_i = max(|g_hat_i| - delta_i, 0),
        s_sub = sqrt(sum_i r_i^2),
        w_i^* = sign(g_hat_i) * r_i / s_sub.

    By Cauchy-Schwarz + L-smoothness, for every alpha in (0, 2*s_sub / L):
        f(x + alpha * v) - f(x) <= -s_sub * alpha + (L / 2) * alpha^2 < 0.
    Returns (certified, unit_direction_v, optimal_alpha, s_sub).
    """
    d = u_mat.shape[0]
    deltas = 0.5 * L * h_vec + eps / h_vec
    r = np.maximum(np.abs(g_comp) - deltas, 0.0)
    s_sub = float(np.linalg.norm(r))
    if s_sub <= 1e-12:
        return False, np.zeros(d, dtype=np.float64), 0.0, 0.0
    w = np.sign(g_comp) * r / s_sub
    v = -(u_mat @ w)
    v /= float(np.linalg.norm(v))
    alpha_opt = s_sub / L
    return True, v, alpha_opt, s_sub


def eval_subspace_simplex_certificate(
    g_acc: np.ndarray,
    chunk_specs: List[Tuple[int, float]],
    eps: float,
    L: float,
) -> Tuple[bool, np.ndarray, float, float]:
    """Exact zero-extra-query multi-chunk orthogonal simplex safety certificate.

    Suppose S = S_1 (+) ... (+) S_m is an orthogonal direct sum of subspaces
    of dimensions k_1,...,k_m, where on each S_ell we queried a regular
    k_ell-simplex of radius h_ell around x:
        g_hat_{S_ell} = (k_ell / ((k_ell + 1) * h_ell)) * sum_{j=0}^{k_ell} y_j s_j.

    By L-smoothness (|f(x + h s_j) - f(x) - h <g, s_j>| <= L*h^2 / 2),
    bounded noise |eta_j| <= eps, and Cauchy-Schwarz on the Parseval frame
    sum_j s_j s_j^T = ((k+1)/k) P_{S_ell}:
        ||g_hat_{S_ell} - P_{S_ell} g||_2 <= sqrt(k_ell) * (L*h_ell/2 + eps/h_ell).

    By orthogonality of S_1,...,S_m (Pythagoras):
        ||g_acc - P_S g||_2 <= E_S := sqrt(sum_ell k_ell * (L*h_ell/2 + eps/h_ell)^2).

    If ||g_acc||_2 > E_S, then for v = -g_acc / ||g_acc||_2:
        -<nabla f(x), v> >= s_lb := ||g_acc||_2 - E_S > 0,
    and every alpha in (0, 2*s_lb / L) is strictly certified safe with
    optimal guaranteed descent -s_lb^2 / (2*L) at alpha^* = s_lb / L.
    """
    d = len(g_acc)
    ng = float(np.linalg.norm(g_acc))
    if ng <= 1e-12 or not chunk_specs:
        return False, np.zeros(d, dtype=np.float64), 0.0, 0.0
    err_sq = sum(
        k_ell * ((0.5 * L * h_ell + eps / h_ell) ** 2)
        for k_ell, h_ell in chunk_specs
    )
    e_s = float(np.sqrt(err_sq))
    s_lb = ng - e_s
    if s_lb <= 1e-12:
        return False, np.zeros(d, dtype=np.float64), 0.0, 0.0
    v = -g_acc / ng
    return True, v, s_lb / L, s_lb


def choose_asymmetric_ray_radii(
    h_est: float,
    s_est: float,
    eps: float,
    L: float,
) -> Tuple[float, float]:
    """Select (a, b) for 2-point asymmetric ray certification (-a*v, +b*v)."""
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
            desc_arr = s_est * safe_al - 0.5 * h_est * (safe_al ** 2)
            max_desc = float(np.max(desc_arr))
            if max_desc > best_desc:
                best_desc = max_desc
                best_ab = (float(a), float(b))

    return best_ab if best_desc > 0.0 else best_ab_minreq


def min_ray_slope_threshold(h_est: float, eps: float, L: float) -> float:
    """Minimum worst-case slope required for 2-point variational ray cert."""
    a_grid = np.array(
        [0.005, 0.012, 0.025, 0.042, 0.065, 0.095, 0.125, 0.16, 0.20],
        dtype=np.float64,
    )
    b_grid = np.array(
        [0.010, 0.018, 0.028, 0.042, 0.062, 0.088, 0.115, 0.145],
        dtype=np.float64,
    )
    best = 1e9
    for a in a_grid:
        for b in b_grid:
            ab = a + b
            alphas = np.linspace(0.05 * b, b, 16)
            pen = 0.5 * L * (a * a + (b - alphas) ** 2) / (ab - alphas)
            s_req = float(
                np.min((0.5 * h_est * (b * b - a * a) + 4.0 * eps + ab * pen) / ab)
            )
            if s_req < best:
                best = s_req
    return best


# ---------------------------------------------------------------------------
# Subspace & Regular Simplex Geometry Helpers
# ---------------------------------------------------------------------------

def make_regular_simplex_in_basis(q_basis: np.ndarray) -> np.ndarray:
    """Embed a unit regular k-simplex into orthonormal basis Q (d x k).

    Returns S of shape (d, k + 1) satisfying:
      - ||S[:, j]||_2 = 1 for all j = 0,...,k
      - sum_{j=0}^k S[:, j] = 0
      - S[:, i]^T S[:, j] = -1 / k for i != j
      - (k / (k + 1)) * S S^T = Q Q^T = P_S
    """
    k = q_basis.shape[1]
    helmert = np.zeros((k, k + 1), dtype=np.float64)
    for i in range(k):
        val = 1.0 / np.sqrt((i + 1) * (i + 2))
        helmert[i, : i + 1] = val
        helmert[i, i + 1] = -(i + 1) * val
    verts = helmert * np.sqrt((k + 1) / k)
    return q_basis @ verts


def sample_orthonormal_complement(
    d: int,
    k: int,
    q_prev: Optional[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample k orthonormal columns in R^d orthogonal to q_prev."""
    raw = rng.normal(size=(d, k))
    if q_prev is not None and q_prev.shape[1] > 0:
        # Two-pass Modified Gram-Schmidt for machine-precision orthogonality
        raw = raw - q_prev @ (q_prev.T @ raw)
        raw = raw - q_prev @ (q_prev.T @ raw)
    q_mat, _ = np.linalg.qr(raw)
    return q_mat[:, :k]


# ---------------------------------------------------------------------------
# Algorithm (a): FixedBatch-LS
# ---------------------------------------------------------------------------

def fixed_batch_ls(
    oracle: WorstCaseAdversarialOracle,
    d: int,
    L: float,
    rng: np.random.Generator,
    h: float = 0.08,
) -> np.ndarray:
    """Single-batch orthonormal probes + minimum-norm LS gradient + safe gate."""
    x0 = np.zeros(d, dtype=np.float64)
    y0 = oracle.query(x0)

    k = min(d, oracle.budget - oracle.calls - 1)
    if k <= 0:
        return x0

    raw = rng.normal(size=(d, k))
    u_mat, _ = np.linalg.qr(raw)
    diffs = np.zeros(k, dtype=np.float64)
    for i in range(k):
        yi = oracle.query(x0 + h * u_mat[:, i])
        diffs[i] = (yi - y0) / h

    g_ls = u_mat @ diffs
    ng = float(np.linalg.norm(g_ls))
    if ng < 1e-12:
        return x0

    v = -g_ls / ng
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
    """Original Sec31 baseline: k = min(d, (T-2)//2) CD pairs + 2-pt Taylor ray."""
    x0 = np.zeros(d, dtype=np.float64)
    k = min(d, (oracle.budget - 2) // 2)
    if k <= 0:
        return x0
    if r is None:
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
# Algorithm (c): SafeAdaptiveCD-v2 (v2 2-Stage Adaptive CD Baseline)
# ---------------------------------------------------------------------------

def safe_adaptive_cd_v2(
    oracle: WorstCaseAdversarialOracle,
    d: int,
    L: float,
    rng: np.random.Generator,
    h: float = 0.20,
    k1: int = 15,
) -> np.ndarray:
    """Two-stage adaptive safe central-difference optimization (v2)."""
    x = np.zeros(d, dtype=np.float64)
    y0 = oracle.query(x)

    k1_use = min(k1, d, (oracle.budget - oracle.calls - 2) // 2)
    if k1_use < 1:
        return x

    raw1 = rng.normal(size=(d, k1_use))
    u1, _ = np.linalg.qr(raw1)
    g_hat = np.zeros(d, dtype=np.float64)
    g_comp = np.zeros(k1_use, dtype=np.float64)
    c_comp = np.zeros(k1_use, dtype=np.float64)

    for i in range(k1_use):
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

    if moved_stage1:
        if oracle.budget - oracle.calls < 5:
            return x
        y_cur = oracle.query(x)
        k2 = min(d, (oracle.budget - oracle.calls - 2) // 2)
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
        k2 = min(d - k1_use, (oracle.budget - oracle.calls - 2) // 2)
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


# ---------------------------------------------------------------------------
# Algorithm (d): SafeSubspaceCD-v3 (Multi-Stage Orthogonal Simplex Subspace
# Aggregation + Dual Exact Variational & Cauchy-Schwarz Safety Certificates)
# ---------------------------------------------------------------------------

def safe_subspace_cd_v3(
    oracle: WorstCaseAdversarialOracle,
    d: int,
    L: float,
    rng: np.random.Generator,
    k_stage: int = 28,
    h_base: float = 0.20,
) -> np.ndarray:
    """Multi-stage orthogonal regular-simplex subspace aggregation (v3).

    Key breakthroughs over v2:
      1. Regular k-Simplex Subspace Probing: spans k orthonormal directions in
         only k + 1 queries (vs 2k for central differences), nearly doubling
         the effective subspace dimension (e.g. k=59 vs k=29 at T=64) and
         amplifying projected slope by ~1.43x while canceling isotropic
         curvature bias identically (sum_j s_j = 0).
      2. Zero-Extra-Cost Subspace Curvature Recovery: from the single baseline
         query y0 and simplex mean y_bar, estimates H_S = 2*(y_bar - y0)/h^2
         to adapt both subsequent simplex radius h and asymmetric ray (a, b).
      3. Pre-Screened Orthogonal Subspace Augmentation: if an intermediate
         chunk's estimated slope is below the worst-case ray threshold, skips
         the doomed 2-point ray query and immediately augments an orthogonal
         simplex S_new perp S_acc (exact additive aggregation g_acc += g_new).
      4. Dual Exact Safety Certificates (0.0% violation for any L-smooth f):
         - Primary: Exact Variational 2-Point L-Smooth Ray Certificate with
           curvature-adaptive asymmetric radii and Newton-guided step selection;
         - Fallback (0 extra queries): Exact Multi-Chunk Orthogonal Simplex
           Cauchy-Schwarz L-Smooth Certificate whenever ||g_acc||_2 > E_S.
    """
    x = np.zeros(d, dtype=np.float64)
    while oracle.budget - oracle.calls >= 6:
        y0 = oracle.query(x)
        q_acc: Optional[np.ndarray] = None
        g_acc = np.zeros(d, dtype=np.float64)
        chunk_specs: List[Tuple[int, float]] = []
        h_est_sum = 0.0
        h_est_cnt = 0
        moved = False

        while oracle.budget - oracle.calls >= 5:
            rem = oracle.budget - oracle.calls
            # Reserve 2 queries for ray cert + 1 vertex overhead for simplex
            max_k = rem - 3
            used_dim = 0 if q_acc is None else q_acc.shape[1]
            max_k = min(max_k, d - used_dim)
            if max_k < 1:
                break

            is_final_chunk = (
                (rem <= k_stage + 12)
                or (used_dim + k_stage >= d)
            )
            k_cur = max_k if is_final_chunk else min(k_stage, max_k)

            if h_est_cnt > 0:
                h_cur_est = h_est_sum / h_est_cnt
                h_use = float(np.clip(0.26 - 0.028 * h_cur_est, 0.16, 0.24))
            else:
                h_use = h_base

            q_new = sample_orthonormal_complement(d, k_cur, q_acc, rng)
            s_new = make_regular_simplex_in_basis(q_new)
            ys = np.empty(k_cur + 1, dtype=np.float64)
            for j in range(k_cur + 1):
                ys[j] = oracle.query(x + h_use * s_new[:, j])

            g_new = (k_cur / ((k_cur + 1) * h_use)) * (s_new @ ys)
            h_cur = float(
                np.clip(2.0 * (float(np.mean(ys)) - y0) / (h_use * h_use), 0.5, L)
            )
            h_est_sum += h_cur * k_cur
            h_est_cnt += k_cur
            h_est = h_est_sum / h_est_cnt

            g_acc = g_acc + g_new
            q_acc = q_new if q_acc is None else np.hstack([q_acc, q_new])
            chunk_specs.append((k_cur, h_use))

            ng = float(np.linalg.norm(g_acc))
            if ng < 1e-12:
                if is_final_chunk:
                    break
                continue

            # Pre-screen on non-final chunks to avoid wasting 2 ray queries
            if not is_final_chunk:
                s_req = min_ray_slope_threshold(h_est, oracle.eps, L)
                if ng < 0.85 * s_req:
                    continue

            if oracle.budget - oracle.calls >= 2:
                v = -g_acc / ng
                a, b = choose_asymmetric_ray_radii(h_est, ng, oracle.eps, L)
                yp = oracle.query(x + b * v)
                ym = oracle.query(x - a * v)
                cert, alpha, _ = eval_variational_ray_certificate(
                    ym, yp, a, b, oracle.eps, L, h_est=h_est
                )
                if cert:
                    x = x + alpha * v
                    oracle.set_reference(x)
                    moved = True
                    break

            # Zero-extra-query exact Cauchy-Schwarz subspace certificate fallback
            cert_sub, v_sub, alpha_sub, _ = eval_subspace_simplex_certificate(
                g_acc, chunk_specs, oracle.eps, L
            )
            if cert_sub:
                x = x + alpha_sub * v_sub
                oracle.set_reference(x)
                moved = True
                break

            if is_final_chunk:
                break

        if not moved:
            break

    return x
