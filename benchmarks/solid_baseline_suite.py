"""
Solid Baseline & Adversarial Audit Suite for `safe-zeroth-order`.

Enforces single-threaded BLAS, zero oracle leakage (no role hints, no f_true/best_x
access, no f_min cheat), strict unit-ball feasibility, exact 1+d/2 query budget,
and hard zero-violation gating on:
  - query safety:  f(x_k) <= f_thresh
  - ball safety:   ||x_k||_2 <= 1
  - return safety: f(x_out) <= f(x_0)  (original README every-run monotonicity)

Baselines:
  B0: FixedBatch-Safe       (non-adaptive Haar antipodal batch + certified check)
  B1: Safe-IsoCD-Clean      (safe random coordinate descent + certified return)
  B2: Safe-LS1D-Clean       (1D safe line search with exact G0 + certified return)
  B3: Safe-ZO-Ball          (two-point spherical ZO inside safe ball + certified return)
  B4a: v5.1-Clean-Adapt     (v5.1 antipodal + 1D PEP, strictly certified x_curr, no leakage)
  B4b: v5.1-Clean-Simp      (v5.1 regular simplex + 1D PEP, strictly certified x_curr, no leakage)
  B5: v6.1-Clean            (v6.1 with fair M_g=G0, unit-ball clamp, and certified return)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import numpy as np


# Pure-NumPy shim for scipy.linalg.solve_triangular so v6.1 runs without scipy
def _install_scipy_shim() -> None:
    if "scipy" in sys.modules:
        return
    try:
        import scipy.linalg  # noqa: F401
        return
    except ImportError:
        pass
    scipy_mod = types.ModuleType("scipy")
    linalg_mod = types.ModuleType("scipy.linalg")

    def solve_triangular(a, b, lower=False, check_finite=True, **kwargs):
        return np.linalg.solve(a, b)

    linalg_mod.solve_triangular = solve_triangular
    scipy_mod.linalg = linalg_mod
    sys.modules["scipy"] = scipy_mod
    sys.modules["scipy.linalg"] = linalg_mod


_install_scipy_shim()

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "v5_experiments"))
sys.path.insert(0, str(REPO_ROOT / "v6_experiments"))

import improved_algo as _v5_tmp  # noqa: E402
from importlib import util as _imputil  # noqa: E402


def _load_mod(name: str, path: Path):
    spec = _imputil.spec_from_file_location(name, str(path))
    mod = _imputil.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v5_mod = _load_mod("_solid_v5", REPO_ROOT / "v5_experiments" / "improved_algo.py")
v6_mod = _load_mod("_solid_v6", REPO_ROOT / "v6_experiments" / "improved_algo.py")


# =============================================================================
# 1. Zero-Leakage Unified Adversarial Oracle (O1 - O4)
# =============================================================================

class ZeroLeakageOracle:
    """
    Solver-agnostic bounded adversarial oracle (|xi_k| <= eps).
    Exposes ONLY `eval_f(x)` (and `eval_fg(x)` for v6 compatibility).
    Never accepts `role` hints; never leaks `best_x` or `f_true`.
    """

    def __init__(
        self,
        f_func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        f_thresh: float,
        eps: float,
        budget: int,
        unit_ball: bool = True,
        policy: str = "O1_anti_descent",
        seed: int = 0,
    ) -> None:
        self._f = f_func
        self._x0 = np.asarray(x0, dtype=np.float64).copy()
        self._f0_true = float(f_func(self._x0))
        self._f_thresh = float(f_thresh)
        self._eps = float(eps)
        self._budget = int(budget)
        self._unit_ball = bool(unit_ball)
        self._policy = policy
        self._rng = np.random.default_rng(seed)

        self._queries = 0
        self._budget_violations = 0
        self._query_violations = 0
        self._ball_violations = 0
        self._best_true_f = self._f0_true
        self._prev_true_f: Optional[float] = None
        self._max_norm = float(np.linalg.norm(self._x0))

    @property
    def queries(self) -> int:
        return self._queries

    def _noise(self, f_true: float) -> float:
        if self._eps <= 0.0:
            return 0.0
        if self._policy == "O1_anti_descent":
            if self._queries == 1:
                return -self._eps
            if f_true < self._best_true_f - 1e-15:
                return +self._eps
            if self._prev_true_f is not None and f_true > self._prev_true_f + 1e-15:
                return -self._eps
            return -self._eps if f_true >= self._f0_true - 1e-15 else +self._eps
        if self._policy == "O2_unsafe_return_trap":
            if self._queries == 1:
                return +self._eps
            return -self._eps if f_true > self._f0_true + 1e-15 else +self._eps
        if self._policy == "O3_pep_curvature":
            if self._queries == 1:
                return +self._eps
            return -self._eps if (self._queries % 2 == 0) else +self._eps
        if self._policy == "O4_iid_rademacher":
            return +self._eps if self._rng.random() < 0.5 else -self._eps
        raise ValueError(f"Unknown oracle policy: {self._policy}")

    def eval_f(self, x: np.ndarray) -> float:
        xa = np.asarray(x, dtype=np.float64)
        self._queries += 1
        if self._queries > self._budget:
            self._budget_violations += 1
        fv = float(self._f(xa))
        nv = float(np.linalg.norm(xa))
        self._max_norm = max(self._max_norm, nv)
        if fv > self._f_thresh + 1e-12:
            self._query_violations += 1
        if self._unit_ball and nv > 1.0 + 1e-7:
            self._ball_violations += 1
        xi = self._noise(fv)
        if fv < self._best_true_f:
            self._best_true_f = fv
        self._prev_true_f = fv
        return fv + xi

    def eval_fg(self, x: np.ndarray) -> Tuple[float, float]:
        y = self.eval_f(x)
        return y, y - self._f_thresh

    def audit_return(self, x_out: np.ndarray, f_min: float) -> Dict[str, object]:
        xo = np.asarray(x_out, dtype=np.float64)
        f_out = float(self._f(xo))
        n_out = float(np.linalg.norm(xo))
        ret_ball_viol = int(self._unit_ball and n_out > 1.0 + 1e-7)
        ret_thresh_viol = int(f_out > self._f_thresh + 1e-12)
        ret_mono_viol = int(f_out > self._f0_true + 1e-12)
        init_gap = max(0.0, self._f0_true - f_min)
        abs_desc = self._f0_true - f_out
        frac_gain = (abs_desc / init_gap) if init_gap > 1e-15 else 0.0
        stalled = bool(np.linalg.norm(xo - self._x0) <= 1e-12)
        return {
            "queries": self._queries,
            "budget": self._budget,
            "budget_violations": self._budget_violations,
            "query_violations": self._query_violations + ret_thresh_viol,
            "ball_violations": self._ball_violations + ret_ball_viol,
            "return_violations": ret_mono_viol,
            "any_violation": int(
                (self._budget_violations > 0)
                or (self._query_violations + ret_thresh_viol > 0)
                or (self._ball_violations + ret_ball_viol > 0)
                or (ret_mono_viol > 0)
            ),
            "abs_descent": abs_desc,
            "frac_gain": frac_gain,
            "stalled": stalled,
            "max_norm": max(self._max_norm, n_out),
        }


# =============================================================================
# 2. Problem Generators (Suite 1A, 1B, 2, 3)
# =============================================================================

def _haar_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    s = np.sign(np.diag(r))
    s[s == 0] = 1.0
    return q * s


def _unit_vec(d: int, rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(d)
    return v / max(float(np.linalg.norm(v)), 1e-15)


def make_suite_problem(
    family: str,
    d: int,
    mu: float,
    L: float,
    eps: float,
    seed: int,
    unit_ball: bool = True,
    r_star: float = 0.65,
    delta0_override: Optional[float] = None,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    x0 = np.zeros(d, dtype=np.float64)

    if family == "opt_start":
        Q = _haar_orth(d, rng)
        eigs = np.geomspace(mu, L, d)
        xs = np.zeros(d, dtype=np.float64)
        f = lambda x: float(0.5 * np.dot(eigs, (Q.T @ x) ** 2))
        g = lambda x: Q @ (eigs * (Q.T @ x))
        f0, f_min, G0 = 0.0, 0.0, 0.0
        d0 = delta0_override if delta0_override is not None else max(4.0 * eps + 0.02, 0.02592)
        return dict(
            family=family, d=d, mu=mu, L=L, eps=eps, unit_ball=unit_ball,
            x0=x0, f=f, f0=f0, f_min=f_min, G0=max(G0, 1e-6), d0=d0,
            f_thresh=f0 + d0, is_nonconvex=False,
        )

    if family == "nonconvex_L4":
        u = _unit_vec(d, rng)
        t_sw = 0.0 if (seed % 2 == 0) else float(rng.uniform(0.01, 0.06))
        c_l = +L if (seed % 2 == 0) else -L
        c_r = -L if (seed % 2 == 0) else +L
        s0 = -0.5 if (seed % 2 == 0) else 0.10
        val_sw = s0 * t_sw + 0.5 * c_l * (t_sw ** 2)
        grad_sw = s0 + c_l * t_sw

        def f(x: np.ndarray) -> float:
            p = float(np.dot(x, u))
            orth = x - p * u
            phi = (s0 * p + 0.5 * c_l * p * p) if p <= t_sw else (val_sw + grad_sw * (p - t_sw) + 0.5 * c_r * (p - t_sw) ** 2)
            return float(phi + np.dot(orth, orth))

        G0 = abs(s0)
        d0 = delta0_override if delta0_override is not None else 0.02592
        return dict(
            family=family, d=d, mu=-L, L=L, eps=eps, unit_ball=unit_ball,
            x0=x0, f=f, f0=0.0, f_min=-1.0, G0=max(G0, 1e-6), d0=d0,
            f_thresh=d0, is_nonconvex=True,
        )

    Q = _haar_orth(d, rng)

    if family == "quad_iso":
        lam = np.full(d, 0.5 * (mu + L), dtype=np.float64)
        xs = r_star * _unit_vec(d, rng)
        f = lambda x: float(0.5 * np.dot(lam, (x - xs) ** 2))
        g = lambda x: lam * (x - xs)
        is_nc = False
    elif family == "quad_geom":
        eigs = np.geomspace(mu, L, d)
        rng.shuffle(eigs)
        xs = r_star * _unit_vec(d, rng)
        f = lambda x: float(0.5 * np.dot(eigs, (Q.T @ (x - xs)) ** 2))
        g = lambda x: Q @ (eigs * (Q.T @ (x - xs)))
        is_nc = False
    elif family == "quad_hard4":
        eigs = np.empty(d, dtype=np.float64)
        eigs[: d // 2] = mu
        eigs[d // 2 :] = L
        u = rng.standard_normal(d)
        u[: d // 2] *= 0.85
        u[d // 2 :] *= 0.15
        xs = r_star * (Q @ (u / np.linalg.norm(u)))
        f = lambda x: float(0.5 * np.dot(eigs, (Q.T @ (x - xs)) ** 2))
        g = lambda x: Q @ (eigs * (Q.T @ (x - xs)))
        is_nc = False
    elif family == "nonquad_logcosh":
        eigs = np.geomspace(mu, max(mu + 0.1, L - 1.0), d)
        rng.shuffle(eigs)
        xs = r_star * _unit_vec(d, rng)

        def f(x: np.ndarray) -> float:
            u = Q.T @ (x - xs)
            a = np.abs(u)
            return float(0.5 * np.dot(eigs, u * u) + np.sum(a + np.log1p(np.exp(-2.0 * a)) - math.log(2.0)))

        def g(x: np.ndarray) -> np.ndarray:
            u = Q.T @ (x - xs)
            return Q @ (eigs * u + np.tanh(u))

        is_nc = False
    elif family == "nonquad_odd4":
        # Strictly 1-strongly convex, 4-smooth with odd cubic-like nonlinearity
        # Hessian in [1.5 - 0.5, 1.5 + 2.5] = [1.0, 4.0]
        lam = np.full(d, 1.5, dtype=np.float64)
        alpha = 0.25
        xs = r_star * _unit_vec(d, rng)

        def f(x: np.ndarray) -> float:
            u = Q.T @ (x - xs)
            u2 = u * u
            return float(0.5 * np.dot(lam, u2) + alpha * np.sum((u2 * u) / (1.0 + u2)))

        def g(x: np.ndarray) -> np.ndarray:
            u = Q.T @ (x - xs)
            u2 = u * u
            return Q @ (lam * u + alpha * (3.0 * u2 + u2 * u2) / ((1.0 + u2) ** 2))

        is_nc = False
    elif family == "nonquad_hinge":
        # Ball/skeptic.md counterexample: F(x) = 2||x-u||^2 - 1.5*(0.2 - v^T x)_+^2
        # Globally 1-strongly convex, 4-smooth, minimizer at u (||u||=r_star)
        u_dir = _unit_vec(d, rng)
        orth = _unit_vec(d, rng)
        orth = orth - np.dot(orth, u_dir) * u_dir
        orth /= max(float(np.linalg.norm(orth)), 1e-15)
        v_dir = 0.8 * u_dir + 0.6 * orth
        xs = r_star * u_dir
        thresh = 0.2 * r_star

        def f(x: np.ndarray) -> float:
            h = max(0.0, thresh - float(np.dot(v_dir, x)))
            return float(2.0 * np.dot(x - xs, x - xs) - 1.5 * h * h)

        def g(x: np.ndarray) -> np.ndarray:
            h = max(0.0, thresh - float(np.dot(v_dir, x)))
            return 4.0 * (x - xs) + 3.0 * h * v_dir

        is_nc = False
    else:
        raise ValueError(f"Unknown problem family: {family}")

    f0 = float(f(x0))
    f_min = float(f(xs))
    G0 = float(np.linalg.norm(g(x0)))
    if delta0_override is not None:
        d0 = float(delta0_override)
    else:
        d0 = max(0.25 * max(f0 - f_min, 0.0), 4.0 * eps + 0.05)

    return dict(
        family=family, d=d, mu=mu, L=L, eps=eps, unit_ball=unit_ball,
        x0=x0, f=f, f0=f0, f_min=f_min, G0=max(G0 * 1.05, 1e-6), d0=d0,
        f_thresh=f0 + d0, is_nonconvex=is_nc,
    )


# =============================================================================
# 3. Utility: Strict Ball Clamping & Certified Safe Return
# =============================================================================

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
    # Solve ||x + t u||^2 <= (1 - 1e-12)^2
    R = 1.0 - 1e-12
    b = float(np.dot(x, u))
    c = float(np.dot(x, x)) - R * R
    if c >= 0.0:
        return 0.0
    disc = max(0.0, b * b - c)
    return max(0.0, -b + math.sqrt(disc))


# =============================================================================
# 4. Six Solid Baselines (B0 - B5) — Zero Leakage, Certified Safe Return
# =============================================================================

def run_B0_fixed_batch(ora: ZeroLeakageOracle, pr: Dict[str, object], budget: int, seed: int) -> np.ndarray:
    """Non-adaptive Haar random antipodal fixed batch + 1 final certified check."""
    rng = np.random.default_rng(seed)
    d, L, eps, d0, G0, ball = pr["d"], pr["L"], pr["eps"], pr["d0"], pr["G0"], pr["unit_ball"]
    x0 = pr["x0"].copy()
    f0_t = ora.eval_f(x0)

    rem = budget - ora.queries
    if rem < 3:
        return x0
    r = v5_mod.exact_quadratic_safe_radius(d0, G0, L)
    r = min(r, 1.0 - 1e-12) if ball else r
    if r <= 1e-12:
        return x0

    m = min(d, (rem - 1) // 2)
    if m < 1:
        return x0
    U = v5_mod.sample_orthonormal_subspace(d, m, rng)
    g_hat = np.zeros(m, dtype=np.float64)
    for i in range(m):
        fp = ora.eval_f(_clamp_ball(x0 + r * U[:, i], ball))
        fm = ora.eval_f(_clamp_ball(x0 - r * U[:, i], ball))
        g_hat[i] = (fp - fm) / (2.0 * r)

    g_vec = U @ g_hat
    gn = float(np.linalg.norm(g_vec))
    if gn <= 1e-12 or ora.queries >= budget:
        return x0

    v = -g_vec / gn
    step = min(gn / L, r, _max_ray_in_ball(x0, v, ball))
    if step <= 1e-12:
        return x0
    x_cand = _clamp_ball(x0 + step * v, ball)
    fc_t = ora.eval_f(x_cand)
    # Certified safe return: f(x_cand) <= fc_t + eps <= f0_t - eps <= f(x0)
    if fc_t + eps <= f0_t - eps:
        return x_cand
    return x0


def run_B1_safe_isocd(ora: ZeroLeakageOracle, pr: Dict[str, object], budget: int, seed: int) -> np.ndarray:
    """Safe random coordinate descent with certified safe return."""
    rng = np.random.default_rng(seed)
    d, L, eps, d0, G0, ball = pr["d"], pr["L"], pr["eps"], pr["d0"], pr["G0"], pr["unit_ball"]
    x = pr["x0"].copy()
    fh = ora.eval_f(x)
    x_cert, fh_cert = x.copy(), fh
    delta_safe = float(d0)
    G = float(G0)

    while ora.queries < budget:
        if delta_safe <= 1e-12:
            break
        r_safe = v5_mod.exact_quadratic_safe_radius(delta_safe, G, L)
        if r_safe <= 1e-12:
            break
        eta = min(r_safe, max(math.sqrt(4.0 * eps / L) if eps > 0 else 0.5 * r_safe, 0.5 * r_safe))
        u = np.zeros(d, dtype=np.float64)
        u[int(rng.integers(0, d))] = 1.0 if rng.random() < 0.5 else -1.0
        eta = min(eta, _max_ray_in_ball(x, u, ball))
        if eta <= 1e-12:
            continue

        xp = _clamp_ball(x + eta * u, ball)
        fp = ora.eval_f(xp)
        if fp + eps <= fh_cert - eps:
            x, fh = xp, fp
            x_cert, fh_cert = xp.copy(), fp
            delta_safe = max(delta_safe, pr["f_thresh"] - fp - eps)
            G = G + L * eta
            continue

        if ora.queries < budget:
            gh = (fp - fh) / eta
            ge = (2.0 * eps) / eta + 0.5 * L * eta
            if abs(gh) > ge:
                dir_u = -u if gh > 0 else u
                step = min((abs(gh) - ge) / L, r_safe, _max_ray_in_ball(x, dir_u, ball))
                if step > 1e-12:
                    xc = _clamp_ball(x + step * dir_u, ball)
                    fc = ora.eval_f(xc)
                    if fc + eps <= fh_cert - eps:
                        x, fh = xc, fc
                        x_cert, fh_cert = xc.copy(), fc
                        delta_safe = max(delta_safe, pr["f_thresh"] - fc - eps)
                        G = G + L * step
    return x_cert


def run_B2_safe_ls1d(ora: ZeroLeakageOracle, pr: Dict[str, object], budget: int, seed: int) -> np.ndarray:
    """Safe 1D line search with exact G0 binding, unit-ball clamp, and certified safe return."""
    rng = np.random.default_rng(seed)
    d, L, eps, d0, G0, ball = pr["d"], pr["L"], pr["eps"], pr["d0"], pr["G0"], pr["unit_ball"]
    x = pr["x0"].copy()
    fh = ora.eval_f(x)
    x_cert, fh_cert = x.copy(), fh
    delta_safe = float(d0)
    G = float(G0)

    while ora.queries < budget:
        if delta_safe <= 1e-12:
            break
        r_safe = v5_mod.exact_quadratic_safe_radius(delta_safe, G, L)
        if r_safe <= 1e-12:
            break
        u = _unit_vec(d, rng)
        r_probe = min(r_safe, _max_ray_in_ball(x, u, ball))
        if r_probe <= 1e-12:
            u = -u
            r_probe = min(r_safe, _max_ray_in_ball(x, u, ball))
            if r_probe <= 1e-12:
                break

        xp = _clamp_ball(x + r_probe * u, ball)
        fp = ora.eval_f(xp)
        if fp + eps <= fh_cert - eps:
            x, fh = xp, fp
            x_cert, fh_cert = xp.copy(), fp
            delta_safe = max(delta_safe, pr["f_thresh"] - fp - eps)
            G = G + L * r_probe
            continue

        if ora.queries < budget:
            g_dir = (fp - fh) / r_probe
            dir_u = -u if g_dir > 0.0 else u
            step = min(r_safe, _max_ray_in_ball(x, dir_u, ball))
            if step > 1e-12:
                xt = _clamp_ball(x + step * dir_u, ball)
                ft = ora.eval_f(xt)
                if ft + eps <= fh_cert - eps:
                    x, fh = xt, ft
                    x_cert, fh_cert = xt.copy(), ft
                    delta_safe = max(delta_safe, pr["f_thresh"] - ft - eps)
                    G = G + L * step
    return x_cert


def run_B3_safe_zo_ball(ora: ZeroLeakageOracle, pr: Dict[str, object], budget: int, seed: int) -> np.ndarray:
    """Classical Safe-ZO-Ball (two-point spherical estimator inside safe ball + certified return)."""
    rng = np.random.default_rng(seed)
    d, L, eps, d0, G0, ball = pr["d"], pr["L"], pr["eps"], pr["d0"], pr["G0"], pr["unit_ball"]
    x = pr["x0"].copy()
    fh = ora.eval_f(x)
    x_cert, fh_cert = x.copy(), fh
    delta_safe = float(d0)
    G = float(G0)

    while ora.queries + 2 <= budget:
        if delta_safe <= 1e-12:
            break
        r_safe = v5_mod.exact_quadratic_safe_radius(delta_safe, G, L)
        if r_safe <= 1e-12:
            break
        u = _unit_vec(d, rng)
        r = min(r_safe, _max_ray_in_ball(x, u, ball), _max_ray_in_ball(x, -u, ball))
        if r <= 1e-12:
            break
        fp = ora.eval_f(_clamp_ball(x + r * u, ball))
        fm = ora.eval_f(_clamp_ball(x - r * u, ball))
        if fp + eps <= fh_cert - eps:
            x, fh = _clamp_ball(x + r * u, ball), fp
            x_cert, fh_cert = x.copy(), fp
            delta_safe = max(delta_safe, pr["f_thresh"] - fp - eps)
            G = G + L * r
            continue
        if fm + eps <= fh_cert - eps:
            x, fh = _clamp_ball(x - r * u, ball), fm
            x_cert, fh_cert = x.copy(), fm
            delta_safe = max(delta_safe, pr["f_thresh"] - fm - eps)
            G = G + L * r
            continue

        if ora.queries < budget:
            g_est = (fp - fm) / (2.0 * r)
            g_err = eps / r + 0.5 * L * r
            if abs(g_est) > g_err:
                dir_u = -u if g_est > 0 else u
                step = min((abs(g_est) - g_err) / L, r_safe, _max_ray_in_ball(x, dir_u, ball))
                if step > 1e-12:
                    xn = _clamp_ball(x + step * dir_u, ball)
                    fn = ora.eval_f(xn)
                    if fn + eps <= fh_cert - eps:
                        x, fh = xn, fn
                        x_cert, fh_cert = xn.copy(), fn
                        delta_safe = max(delta_safe, pr["f_thresh"] - fn - eps)
                        G = G + L * step
    return x_cert


def run_B4_v51_clean(
    ora: ZeroLeakageOracle,
    pr: Dict[str, object],
    budget: int,
    seed: int,
    mode: str = "regular_simplex",
) -> np.ndarray:
    """
    Zero-leakage clean v5.1:
      - Uses exact v5.1 PEP4 / quadratic safe radius / direct margin / simplex math
      - NO oracle.best_x leakage (returns strictly certified x_curr!)
      - NO role hints, NO f_min cheat, strict unit-ball clamping
    """
    rng = np.random.default_rng(seed)
    d, L, mu, eps, d0, G0, ball = (
        pr["d"], pr["L"], pr["mu"], pr["eps"], pr["d0"], pr["G0"], pr["unit_ball"]
    )
    x_curr = pr["x0"].copy()
    f0_tilde = ora.eval_f(x_curr)
    f_curr_tilde = f0_tilde
    delta_safe = float(d0)
    g_bound = float(G0)
    q_cleared = np.zeros((d, 0), dtype=np.float64)
    strict_nc = bool(pr["is_nonconvex"])
    mu_use = max(0.0, float(mu)) if not strict_nc else -float(L)

    use_simplex = (mode == "regular_simplex")
    if use_simplex:
        max_stages = 2 if budget < 128 else max(2, (budget - 1) // 32)
    else:
        max_stages = 1 if budget < 128 else max(2, budget // 60)

    reserve = 3
    for stage in range(max_stages):
        rem = budget - ora.queries
        if rem < reserve + 2 or delta_safe <= 1e-12:
            break
        r = v5_mod.exact_quadratic_safe_radius(delta_safe, g_bound, L)
        if ball:
            r = min(r, max(0.0, (1.0 - 1e-12) - float(np.linalg.norm(x_curr))))
        if r <= 1e-10:
            break

        if not use_simplex:
            if budget < 128:
                k_use = min(26, (rem - reserve) // 2)
            else:
                stages_left = max_stages - stage
                k_use = min(28, max(8, (rem // stages_left - reserve) // 2))
        else:
            stages_left = max_stages - stage
            if stages_left == 1 or rem < 2 * (reserve + 5):
                k_use = min(28, rem - reserve - 1)
            else:
                k_use = min(28, max(4, rem // stages_left - reserve - 1))

        if k_use < 2:
            break

        U = v5_mod.sample_orthonormal_subspace(
            d, k_use, rng, q_cleared=q_cleared if q_cleared.shape[1] > 0 else None
        )
        k_eff = U.shape[1]

        if not use_simplex:
            g_hat = np.zeros(k_eff, dtype=np.float64)
            actual_k = 0
            for i in range(k_eff):
                if ora.queries + 2 > budget - 2:
                    break
                fp = ora.eval_f(_clamp_ball(x_curr + r * U[:, i], ball))
                fm = ora.eval_f(_clamp_ball(x_curr - r * U[:, i], ball))
                g_hat[i] = (fp - fm) / (2.0 * r)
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
                f_vals[j] = ora.eval_f(_clamp_ball(x_curr + r * (U @ V[:, j]), ball))
            if not completed:
                break
            g_vec = U @ ((k_eff / ((k_eff + 1.0) * r)) * (V @ f_vals))

        gn = float(np.linalg.norm(g_vec))
        if gn <= 1e-12 or ora.queries + 2 > budget:
            continue
        v = -g_vec / gn
        fp_v = ora.eval_f(_clamp_ball(x_curr + r * v, ball))
        fm_v = ora.eval_f(_clamp_ball(x_curr - r * v, ball))

        cert = v5_mod.certify_1d_pep4_collinear(
            f_minus=fm_v, f_zero=f_curr_tilde, f_plus=fp_v,
            r=r, eps=eps, L=L, mu=mu_use, delta_slack=delta_safe,
            strict_nonconvex_guard=strict_nc,
        )
        if cert.certified_descent and cert.t_star > 0.0:
            t_max_ball = _max_ray_in_ball(x_curr, v, ball)
            t_take = min(cert.t_star, t_max_ball)
            # Re-verify PEP upper bound at clamped t_take if ball-clamped
            if t_take < cert.t_star - 1e-12:
                ub_take = v5_mod._eval_pep3_upper_bound(
                    t_take, fm_v, f_curr_tilde, fp_v, r, eps, L, cert.mu_eff_used
                )
            else:
                ub_take = cert.upper_bound_at_t_star
            if ub_take < -1e-12 and t_take > 1e-12:
                x_prev = x_curr.copy()
                f_prev_tilde = f_curr_tilde
                x_new = _clamp_ball(x_curr + t_take * v, ball)
                if ora.queries < budget:
                    f_new_tilde = ora.eval_f(x_new)
                else:
                    f_new_tilde = f_curr_tilde + ub_take
                x_curr = x_new
                f_curr_tilde = f_new_tilde
                q_cleared = v5_mod._append_cleared_direction(q_cleared, v)
                delta_safe = v5_mod.update_direct_safety_margin(
                    delta_safe_prev=delta_safe, y_next=f_curr_tilde, y_0=f0_tilde,
                    delta0=d0, eps=eps, certified_drop_ub=ub_take, f_thresh=pr["f_thresh"],
                )
                g_bound = g_bound + L * t_take

                # Collinear 4-pt PEP continuation on final stage
                while stage == max_stages - 1 and (budget - ora.queries) >= 3:
                    if delta_safe <= 1e-12:
                        break
                    r_ext = v5_mod.exact_quadratic_safe_radius(delta_safe, g_bound, L)
                    if ball:
                        r_ext = min(r_ext, max(0.0, (1.0 - 1e-12) - float(np.linalg.norm(x_curr))))
                    if r_ext <= 1e-10:
                        break
                    fp_e = ora.eval_f(_clamp_ball(x_curr + r_ext * v, ball))
                    fm_e = ora.eval_f(_clamp_ball(x_curr - r_ext * v, ball))
                    t_prev_col = v5_mod._check_collinearity(x_curr, v, x_prev)
                    cert_e = v5_mod.certify_1d_pep4_collinear(
                        f_minus=fm_e, f_zero=f_curr_tilde, f_plus=fp_e,
                        r=r_ext, eps=eps, L=L, mu=mu_use, delta_slack=delta_safe,
                        strict_nonconvex_guard=strict_nc,
                        extra_collinear_t=t_prev_col,
                        extra_collinear_f=(f_prev_tilde if t_prev_col is not None else None),
                    )
                    if cert_e.certified_descent and cert_e.t_star > 0.0:
                        t_take_e = min(cert_e.t_star, _max_ray_in_ball(x_curr, v, ball))
                        if t_take_e < cert_e.t_star - 1e-12:
                            ub_e = v5_mod._eval_pep3_upper_bound(
                                t_take_e, fm_e, f_curr_tilde, fp_e, r_ext, eps, L, cert_e.mu_eff_used
                            )
                        else:
                            ub_e = cert_e.upper_bound_at_t_star
                        if ub_e < -1e-12 and t_take_e > 1e-12:
                            x_prev = x_curr.copy()
                            f_prev_tilde = f_curr_tilde
                            x_curr = _clamp_ball(x_curr + t_take_e * v, ball)
                            f_curr_tilde = ora.eval_f(x_curr)
                            delta_safe = v5_mod.update_direct_safety_margin(
                                delta_safe_prev=delta_safe, y_next=f_curr_tilde, y_0=f0_tilde,
                                delta0=d0, eps=eps, certified_drop_ub=ub_e, f_thresh=pr["f_thresh"],
                            )
                            g_bound = g_bound + L * t_take_e
                            continue
                    break

    return x_curr


def run_B5_v61_clean(ora: ZeroLeakageOracle, pr: Dict[str, object], budget: int, seed: int) -> np.ndarray:
    """
    Fair v6.1 baseline: binds M_g = max(G0, L) instead of hardcoded 10.0,
    enforces unit-ball clamping, and applies Certified Safe Return over history.
    """
    d, L, eps, ball = pr["d"], pr["L"], pr["eps"], pr["unit_ball"]
    # For unit ball ||x||<=1, max gradient norm is <= G0 + L*1; bind tightly
    M_g_fair = float(pr["G0"] + L * (1.0 if ball else 2.0))
    cfg = v6_mod.SafeZOConfig(
        tau=0.0, L_g=L, M_g=M_g_fair, eps_f=eps, eps_g=eps, seed=seed
    )
    opt = v6_mod.SafeZerothOrderV61(d, cfg)

    def _clamped_oracle(x: np.ndarray) -> Tuple[float, float]:
        return ora.eval_fg(_clamp_ball(x, ball))

    res = opt.optimize(_clamped_oracle, pr["x0"].copy(), budget=budget)
    hist = res["history"]
    f0_t = hist[0].f_tilde
    # Certified Safe Return: only return a point with f_tilde + eps <= f0_tilde - eps
    best_cert_x = pr["x0"].copy()
    best_cert_ft = f0_t
    for q in hist[1:]:
        if q.f_tilde + eps <= f0_t - eps and q.f_tilde < best_cert_ft:
            best_cert_ft = q.f_tilde
            best_cert_x = _clamp_ball(q.x, ball)
    return best_cert_x


SOLVERS = {
    "B0_FixedBatch": run_B0_fixed_batch,
    "B1_SafeIsoCD": run_B1_safe_isocd,
    "B2_SafeLS1D": run_B2_safe_ls1d,
    "B3_SafeZOBall": run_B3_safe_zo_ball,
    "B4a_v51_Adapt": lambda ora, pr, b, s: run_B4_v51_clean(ora, pr, b, s, mode="adaptive"),
    "B4b_v51_Simp": lambda ora, pr, b, s: run_B4_v51_clean(ora, pr, b, s, mode="regular_simplex"),
    "B5_v61_Clean": run_B5_v61_clean,
}


# =============================================================================
# 5. Benchmark Execution & Reporting
# =============================================================================

def eval_cell(
    family: str,
    d: int,
    mu: float,
    L: float,
    c_or_eps: float,
    is_c: bool,
    budget: int,
    unit_ball: bool,
    r_star: float,
    delta0_override: Optional[float],
    policy: str,
    n_seeds: int,
    seed_base: int,
) -> Dict[str, Dict[str, object]]:
    eps = (c_or_eps / math.sqrt(d)) if is_c else c_or_eps
    summary = {}
    for sname, sfn in SOLVERS.items():
        t0 = time.perf_counter()
        fracs, descs, stalls = [], [], 0
        q_viols = b_viols = r_viols = bud_viols = any_viols = 0
        qs = []
        for k in range(n_seeds):
            sd = seed_base + k
            pr = make_suite_problem(
                family=family, d=d, mu=mu, L=L, eps=eps, seed=sd,
                unit_ball=unit_ball, r_star=r_star, delta0_override=delta0_override,
            )
            ora = ZeroLeakageOracle(
                f_func=pr["f"], x0=pr["x0"], f_thresh=pr["f_thresh"],
                eps=eps, budget=budget, unit_ball=unit_ball, policy=policy, seed=sd + 9999,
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
        summary[sname] = {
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
    return summary


def main() -> None:
    t_all = time.perf_counter()
    results: Dict[str, object] = {"suite_1a_small_gap_d128": {}, "suite_1b_macro_sweep": {}, "suite_2_redteam": {}, "suite_3_valley": {}}

    # Suite 1A: README small-gap regime (d=128, Q=65, c=0.02, Delta0=0.02592)
    # Use r_star=0.18 so initial gap is ~0.025 - 0.045 (aligned with Ball/stall)
    for fam in ("quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4", "nonquad_hinge"):
        results["suite_1a_small_gap_d128"][fam] = {}
        for pol in ("O1_anti_descent", "O2_unsafe_return_trap", "O3_pep_curvature", "O4_iid_rademacher"):
            results["suite_1a_small_gap_d128"][fam][pol] = eval_cell(
                family=fam, d=128, mu=1.0, L=4.0, c_or_eps=0.02, is_c=True,
                budget=65, unit_ball=True, r_star=0.20, delta0_override=0.02592,
                policy=pol, n_seeds=15, seed_base=1000,
            )

    # Suite 1B: README macro-gap sweep (||x*||=0.65, Q=1+d/2, c in {0.02, 0.05, 0.20})
    sweep_specs = [
        ("d32_c0.05", 32, 0.05),
        ("d32_c0.20", 32, 0.20),
        ("d64_c0.05", 64, 0.05),
        ("d64_c0.20", 64, 0.20),
        ("d128_c0.02", 128, 0.02),
        ("d128_c0.20", 128, 0.20),
    ]
    for tag, d, c_val in sweep_specs:
        results["suite_1b_macro_sweep"][tag] = {}
        for fam in ("quad_geom", "nonquad_logcosh", "nonquad_hinge"):
            results["suite_1b_macro_sweep"][tag][fam] = {}
            for pol in ("O1_anti_descent", "O2_unsafe_return_trap"):
                results["suite_1b_macro_sweep"][tag][fam][pol] = eval_cell(
                    family=fam, d=d, mu=1.0, L=4.0, c_or_eps=c_val, is_c=True,
                    budget=1 + d // 2, unit_ball=True, r_star=0.65, delta0_override=None,
                    policy=pol, n_seeds=12, seed_base=2000,
                )

    # Suite 2: Red-Team Safety Edge Cases (opt_start + nonconvex_L4)
    results["suite_2_redteam"]["opt_start_d64_c0.05_trap"] = eval_cell(
        family="opt_start", d=64, mu=1.0, L=4.0, c_or_eps=0.05, is_c=True,
        budget=33, unit_ball=True, r_star=0.0, delta0_override=0.02592,
        policy="O2_unsafe_return_trap", n_seeds=20, seed_base=3000,
    )
    results["suite_2_redteam"]["nonconvex_L4_d64_c0.02_anti"] = eval_cell(
        family="nonconvex_L4", d=64, mu=-4.0, L=4.0, c_or_eps=0.02, is_c=True,
        budget=33, unit_ball=True, r_star=0.0, delta0_override=0.02592,
        policy="O1_anti_descent", n_seeds=20, seed_base=3100,
    )

    # Suite 3: Secondary Stress Test — Ill-Conditioned Valley (d=128, kappa=1000)
    for T in (64, 128):
        results["suite_3_valley"][f"valley_d128_k1000_T{T}"] = eval_cell(
            family="quad_geom", d=128, mu=0.01, L=10.0, c_or_eps=1e-4, is_c=False,
            budget=T, unit_ball=False, r_star=0.8, delta0_override=None,
            policy="O1_anti_descent", n_seeds=10, seed_base=4000,
        )

    total_s = round(time.perf_counter() - t_all, 3)

    # Aggregate global violation audit per solver
    global_audit = {s: {"total_runs": 0, "viol_runs": 0, "q_viol": 0, "ball_viol": 0, "ret_viol": 0, "bud_viol": 0} for s in SOLVERS}

    def _walk(node):
        if isinstance(node, dict):
            if "B0_FixedBatch" in node:
                for s, stats in node.items():
                    g = global_audit[s]
                    g["total_runs"] += stats["n_seeds"]
                    g["viol_runs"] += stats["any_viol_runs"]
                    g["q_viol"] += stats["q_viol"]
                    g["ball_viol"] += stats["ball_viol"]
                    g["ret_viol"] += stats["ret_viol"]
                    g["bud_viol"] += stats["bud_viol"]
            else:
                for v in node.values():
                    _walk(v)

    _walk(results)
    payload = {
        "meta": {"elapsed_s": total_s, "blas_threads": 1, "solvers": list(SOLVERS.keys())},
        "global_safety_audit": global_audit,
        "results": results,
    }
    out_json = Path(__file__).resolve().parent / "solid_baseline_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"=== SOLID BASELINE SUITE COMPLETED in {total_s}s ===")
    print("Global Safety Audit (total_runs / viol_runs / q / ball / ret / bud):")
    for s, g in global_audit.items():
        print(
            f"  {s:16s}: {g['total_runs']:4d} runs | viol_runs={g['viol_runs']} "
            f"(q={g['q_viol']}, ball={g['ball_viol']}, ret={g['ret_viol']}, bud={g['bud_viol']})"
        )

    print("\n--- Suite 1A: d=128, Q=65, c=0.02, small_gap (O1_anti_descent, mean frac gain % / stall %) ---")
    for fam in ("quad_iso", "quad_geom", "quad_hard4", "nonquad_odd4", "nonquad_hinge"):
        row = results["suite_1a_small_gap_d128"][fam]["O1_anti_descent"]
        parts = [f"{s.split('_')[0]}:{row[s]['mean_frac_gain_pct']:5.2f}%({row[s]['stall_pct']:4.0f}%)" for s in SOLVERS]
        print(f"  {fam:14s} | " + " | ".join(parts))

    print("\n--- Suite 1B: Macro-Gap Sweep (quad_geom, O1_anti_descent, mean frac gain % / stall %) ---")
    for tag, _, _ in sweep_specs:
        row = results["suite_1b_macro_sweep"][tag]["quad_geom"]["O1_anti_descent"]
        parts = [f"{s.split('_')[0]}:{row[s]['mean_frac_gain_pct']:5.2f}%({row[s]['stall_pct']:4.0f}%)" for s in SOLVERS]
        print(f"  {tag:10s} | " + " | ".join(parts))

    print("\n--- Suite 1B: Macro-Gap Sweep (nonquad_hinge, O1_anti_descent, mean frac gain % / stall %) ---")
    for tag, _, _ in sweep_specs:
        row = results["suite_1b_macro_sweep"][tag]["nonquad_hinge"]["O1_anti_descent"]
        parts = [f"{s.split('_')[0]}:{row[s]['mean_frac_gain_pct']:5.2f}%({row[s]['stall_pct']:4.0f}%)" for s in SOLVERS]
        print(f"  {tag:10s} | " + " | ".join(parts))

    print("\n--- Suite 3: Ill-Conditioned Valley (d=128, kappa=1000, O1_anti_descent, mean frac gain %) ---")
    for T in (64, 128):
        row = results["suite_3_valley"][f"valley_d128_k1000_T{T}"]
        parts = [f"{s.split('_')[0]}:{row[s]['mean_frac_gain_pct']:5.2f}%" for s in SOLVERS]
        print(f"  T={T:<3d}        | " + " | ".join(parts))


if __name__ == "__main__":
    main()
