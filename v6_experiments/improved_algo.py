from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import solve_triangular


@dataclass
class OracleQuery:
    """Single evaluated point stored in history/archive."""

    x: np.ndarray
    f_tilde: float
    g_tilde: float
    g_upper: float
    g_lower: float


@dataclass
class SafeZOConfig:
    """Configuration for Safe Zeroth-Order v6.1 optimizer."""

    tau: float = 0.0
    tau_eps: float = 1e-11
    L_g: float = 4.0
    M_g: float = 10.0
    eps_f: float = 1e-3
    eps_g: float = 1e-3
    # Archive selection (Must-Fix #2)
    mgs_tol: float = 0.45
    max_archive_basis: int = 8
    # Subspace & momentum (Must-Fix #3)
    max_subspace_dim: int = 3
    momentum_beta: float = 0.88
    subspace_orth_tol: float = 0.25
    # Strong-noise-gated BB / L-BFGS(m=2)
    lbfgs_memory: int = 2
    curv_snr_mult: float = 3.0
    curv_cos_min: float = 1e-3
    bb_min: float = 1e-4
    bb_max: float = 1e3
    # Trust region & step control
    init_tr_radius: float = 1.0
    min_tr_radius: float = 1e-5
    max_tr_radius: float = 20.0
    boundary_shrink: float = 0.95
    boost_factor: float = 2.0
    enable_boost: bool = True
    seed: int = 0


class SafeArchive:
    """Annular distance window + Modified Gram-Schmidt residual-norm archive.

    Implements Must-Fix #2:
      - Optimal scale anchor r* = 2 * sqrt(eps_g / L_g)
      - Annular window r_i in [0.25 * r*, min(4 * r*, sqrt(2 * s_m / L_g))]
      - Hard exclusion of far points to prevent delta_{g,i} from locking boundary sliding
      - Modified Gram-Schmidt residual norm ||(I - P_{1:j-1}) v_j||_2 >= 0.45
    """

    def __init__(
        self,
        dim: int,
        L_g: float,
        eps_g: float,
        mgs_tol: float = 0.45,
        max_basis: int = 8,
    ) -> None:
        self.dim = dim
        self.L_g = float(L_g)
        self.eps_g = float(eps_g)
        self.mgs_tol = float(mgs_tol)
        self.max_basis = int(min(max_basis, dim))
        self.r_star = 2.0 * np.sqrt(max(self.eps_g, 1e-12) / max(self.L_g, 1e-12))

        self._capacity = 128
        self._count = 0
        self._X = np.empty((self._capacity, dim), dtype=np.float64)
        self._f_tilde = np.empty(self._capacity, dtype=np.float64)
        self._g_tilde = np.empty(self._capacity, dtype=np.float64)
        self._g_upper = np.empty(self._capacity, dtype=np.float64)
        self._g_lower = np.empty(self._capacity, dtype=np.float64)

    def __len__(self) -> int:
        return self._count

    def add(self, q: OracleQuery) -> None:
        if self._count >= self._capacity:
            new_cap = self._capacity * 2
            self._X = np.resize(self._X, (new_cap, self.dim))
            self._f_tilde = np.resize(self._f_tilde, new_cap)
            self._g_tilde = np.resize(self._g_tilde, new_cap)
            self._g_upper = np.resize(self._g_upper, new_cap)
            self._g_lower = np.resize(self._g_lower, new_cap)
            self._capacity = new_cap
        idx = self._count
        self._X[idx] = q.x
        self._f_tilde[idx] = q.f_tilde
        self._g_tilde[idx] = q.g_tilde
        self._g_upper[idx] = q.g_upper
        self._g_lower[idx] = q.g_lower
        self._count += 1

    def window_bounds(self, s_m: float) -> Tuple[float, float]:
        r_min = 0.25 * self.r_star
        s_pos = max(0.0, float(s_m))
        r_slack = np.sqrt(2.0 * s_pos / max(self.L_g, 1e-12))
        r_max = min(4.0 * self.r_star, r_slack)
        return r_min, r_max

    def select(
        self,
        x_m: np.ndarray,
        s_m: float,
        preferred_subspace: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Select well-conditioned archive points in the annular window around x_m.

        Returns:
            D: (d, p) displacement matrix [x_i - x_m]
            Q: (d, p) orthonormal basis of col(D)
            R: (p, p) upper triangular factor such that D = Q @ R
            radii: (p,) distances r_i
            m_g_vec: (p,) midpoints (g_upper_i + g_lower_i) / 2
            h_g_vec: (p,) half-widths (g_upper_i - g_lower_i) / 2
        """
        empty = (
            np.empty((self.dim, 0), dtype=np.float64),
            np.empty((self.dim, 0), dtype=np.float64),
            np.empty((0, 0), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
        if self._count == 0:
            return empty

        r_min, r_max = self.window_bounds(s_m)
        if r_max < r_min:
            return empty

        X = self._X[: self._count]
        diffs = X - x_m
        dists = np.linalg.norm(diffs, axis=1)
        mask = (dists >= r_min) & (dists <= r_max)
        cand_idx = np.nonzero(mask)[0]
        if cand_idx.size == 0:
            return empty

        cand_diffs = diffs[cand_idx]
        cand_dists = dists[cand_idx]
        cand_h = 0.5 * (self._g_upper[cand_idx] - self._g_lower[cand_idx])

        score = cand_h / cand_dists + 0.5 * self.L_g * cand_dists
        if preferred_subspace is not None and preferred_subspace.shape[1] > 0:
            unit_dirs = cand_diffs / cand_dists[:, None]
            proj = unit_dirs @ preferred_subspace
            align = np.linalg.norm(proj, axis=1)
            score = score / (1.0 + 0.5 * align)

        order = np.argsort(score)
        selected_cols: List[np.ndarray] = []
        selected_q: List[np.ndarray] = []
        selected_idx: List[int] = []

        for pos in order:
            if len(selected_idx) >= self.max_basis:
                break
            d_vec = cand_diffs[pos]
            r_val = cand_dists[pos]
            v = d_vec / r_val

            w = v.copy()
            for q_prev in selected_q:
                w -= np.dot(q_prev, w) * q_prev
            res_norm = float(np.linalg.norm(w))
            if res_norm >= self.mgs_tol:
                selected_q.append(w / res_norm)
                selected_cols.append(d_vec)
                selected_idx.append(int(cand_idx[pos]))

        if not selected_idx:
            return empty

        D = np.column_stack(selected_cols)
        Q, R = np.linalg.qr(D, mode="reduced")
        diag_r = np.diag(R)
        signs = np.where(diag_r < 0.0, -1.0, 1.0)
        Q = Q * signs[None, :]
        R = R * signs[:, None]

        idx_arr = np.array(selected_idx, dtype=np.int64)
        radii = dists[idx_arr]
        m_g_vec = 0.5 * (self._g_upper[idx_arr] + self._g_lower[idx_arr])
        h_g_vec = 0.5 * (self._g_upper[idx_arr] - self._g_lower[idx_arr])
        return D, Q, R, radii, m_g_vec, h_g_vec


class SafeTrustRegionCertifier:
    """Deterministic zero-violation safety envelope certifier."""

    def __init__(
        self,
        tau: float,
        tau_eps: float,
        L_g: float,
        M_g: float,
        eps_g: float,
        boundary_shrink: float = 0.95,
    ) -> None:
        self.tau = float(tau)
        self.tau_eps = float(tau_eps)
        self.tau_safe = self.tau - self.tau_eps
        self.L_g = float(L_g)
        self.M_g = float(M_g)
        self.eps_g = float(eps_g)
        self.boundary_shrink = float(boundary_shrink)

        self.x_m: Optional[np.ndarray] = None
        self.g_bar_m: float = self.tau_safe
        self.g_low_m: float = self.tau_safe
        self.m_g: float = self.tau_safe
        self.h_g: float = 0.0

        self.D: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.Q: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.R: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.radii: np.ndarray = np.empty(0, dtype=np.float64)
        self.m_g_vec: np.ndarray = np.empty(0, dtype=np.float64)
        self.h_g_vec: np.ndarray = np.empty(0, dtype=np.float64)
        self.err_vec: np.ndarray = np.empty(0, dtype=np.float64)
        self.has_multi: bool = False

    @property
    def slack(self) -> float:
        return max(0.0, self.tau_safe - self.g_bar_m)

    def update_anchor(
        self,
        x_m: np.ndarray,
        g_tilde_m: float,
        u_prev_m: float,
        archive: SafeArchive,
        preferred_subspace: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """Update certifier at new anchor x_m and refresh local archive geometry."""
        self.x_m = x_m.copy()
        self.g_bar_m = float(min(g_tilde_m + self.eps_g, u_prev_m))
        self.g_low_m = float(g_tilde_m - self.eps_g)
        if self.g_low_m > self.g_bar_m:
            self.g_low_m = self.g_bar_m
        self.m_g = 0.5 * (self.g_bar_m + self.g_low_m)
        self.h_g = 0.5 * (self.g_bar_m - self.g_low_m)

        D, Q, R, radii, m_g_vec, h_g_vec = archive.select(
            self.x_m, self.slack, preferred_subspace=preferred_subspace
        )
        self.D = D
        self.Q = Q
        self.R = R
        self.radii = radii
        self.m_g_vec = m_g_vec
        self.h_g_vec = h_g_vec
        self.err_vec = h_g_vec + 0.5 * self.L_g * (radii ** 2)
        self.has_multi = D.shape[1] > 0
        return self.g_low_m, self.g_bar_m

    def _alpha_and_perp(self, dx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        q_proj = self.Q.T @ dx
        alpha = solve_triangular(self.R, q_proj, lower=False, check_finite=False)
        dx_perp = dx - self.D @ alpha
        return alpha, dx_perp

    def upper_bound_ball(self, dx: np.ndarray) -> float:
        norm_dx = float(np.linalg.norm(dx))
        return self.g_bar_m + self.M_g * norm_dx + 0.5 * self.L_g * (norm_dx ** 2)

    def upper_bound_multi(self, dx: np.ndarray) -> float:
        if not self.has_multi:
            return float("inf")
        alpha, dx_perp = self._alpha_and_perp(dx)
        s = 1.0 - float(np.sum(alpha))
        norm_dx = float(np.linalg.norm(dx))
        norm_perp = float(np.linalg.norm(dx_perp))
        return (
            s * self.m_g
            + abs(s) * self.h_g
            + float(np.dot(alpha, self.m_g_vec))
            + float(np.dot(np.abs(alpha), self.err_vec))
            + self.M_g * norm_perp
            + 0.5 * self.L_g * (norm_dx ** 2)
        )

    def upper_bound(self, x: np.ndarray) -> float:
        assert self.x_m is not None
        dx = x - self.x_m
        u_ball = self.upper_bound_ball(dx)
        if not self.has_multi:
            return u_ball
        u_multi = self.upper_bound_multi(dx)
        return min(u_ball, u_multi)

    def is_safe(self, x: np.ndarray) -> Tuple[bool, float]:
        u_val = self.upper_bound(x)
        return (u_val <= self.tau_safe), u_val

    def ball_radius(self) -> float:
        s = self.slack
        if s <= 0.0:
            return 0.0
        disc = self.M_g * self.M_g + 2.0 * self.L_g * s
        return float((-self.M_g + np.sqrt(disc)) / max(self.L_g, 1e-12))

    def max_safe_step(
        self,
        direction: np.ndarray,
        max_step: float = float("inf"),
        apply_shrink: bool = True,
    ) -> float:
        """Compute maximum safe step t in [0, max_step] along ray x_m + t * u (||u||=1)."""
        norm_d = float(np.linalg.norm(direction))
        if norm_d <= 1e-15 or max_step <= 0.0:
            return 0.0
        u = direction / norm_d

        r_ball = self.ball_radius()
        t_ball = min(r_ball * self.boundary_shrink if apply_shrink else r_ball, max_step)
        if not self.has_multi:
            return t_ball

        alpha_u, u_perp = self._alpha_and_perp(u)
        sum_alpha_u = float(np.sum(alpha_u))
        lin_dot = float(np.dot(alpha_u, self.m_g_vec))
        abs_err_dot = float(np.dot(np.abs(alpha_u), self.err_vec))
        perp_pen = self.M_g * float(np.linalg.norm(u_perp))

        def eval_ray(t: float) -> float:
            s = 1.0 - t * sum_alpha_u
            return (
                s * self.m_g
                + abs(s) * self.h_g
                + t * (lin_dot + abs_err_dot + perp_pen)
                + 0.5 * self.L_g * (t * t)
            )

        if np.isfinite(max_step) and eval_ray(max_step) <= self.tau_safe:
            return max_step

        t_lo = 0.0
        t_hi = max(r_ball, 1e-4)
        if np.isfinite(max_step):
            t_hi = min(t_hi, max_step)
        for _ in range(40):
            if eval_ray(t_hi) > self.tau_safe:
                break
            if t_hi >= max_step:
                return max_step
            t_lo = t_hi
            t_hi = min(2.0 * t_hi, max_step)

        for _ in range(40):
            t_mid = 0.5 * (t_lo + t_hi)
            if eval_ray(t_mid) <= self.tau_safe:
                t_lo = t_mid
            else:
                t_hi = t_mid

        t_multi = t_lo * self.boundary_shrink if apply_shrink else t_lo
        return max(t_ball, t_multi)

    def estimate_g_grad_in_subspace(self, V: np.ndarray) -> Optional[np.ndarray]:
        """Estimate projected gradient V^T grad g(x_m) from selected archive."""
        if not self.has_multi or V.shape[1] == 0:
            return None
        Q_V = self.Q.T @ V
        A_V = solve_triangular(self.R, Q_V, lower=False, check_finite=False)
        diff_m = self.m_g_vec - self.m_g
        return A_V.T @ diff_m


class SafeZerothOrderV61:
    """Safe Zeroth-Order Optimizer v6.1."""

    def __init__(self, dim: int, config: SafeZOConfig) -> None:
        self.dim = int(dim)
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.archive = SafeArchive(
            dim=self.dim,
            L_g=config.L_g,
            eps_g=config.eps_g,
            mgs_tol=config.mgs_tol,
            max_basis=config.max_archive_basis,
        )
        self.certifier = SafeTrustRegionCertifier(
            tau=config.tau,
            tau_eps=config.tau_eps,
            L_g=config.L_g,
            M_g=config.M_g,
            eps_g=config.eps_g,
            boundary_shrink=config.boundary_shrink,
        )

    def _safe_eval(
        self,
        oracle: Callable[[np.ndarray], Tuple[float, float]],
        x: np.ndarray,
        u_cert: float,
        history: List[OracleQuery],
    ) -> OracleQuery:
        """Evaluate oracle ONLY after deterministic safety verification."""
        if u_cert > self.certifier.tau_safe + 1e-15:
            raise RuntimeError(
                f"Attempted uncertified query: u_cert={u_cert} > tau_safe={self.certifier.tau_safe}"
            )
        f_tilde, g_tilde = oracle(x)
        g_upper = float(min(g_tilde + self.cfg.eps_g, u_cert))
        g_lower = float(min(g_tilde - self.cfg.eps_g, g_upper))
        q = OracleQuery(
            x=x.copy(),
            f_tilde=float(f_tilde),
            g_tilde=float(g_tilde),
            g_upper=g_upper,
            g_lower=g_lower,
        )
        self.archive.add(q)
        history.append(q)
        return q

    def _build_subspace(
        self,
        prev_step: Optional[np.ndarray],
        step_mom: np.ndarray,
        grad_mom: np.ndarray,
    ) -> Tuple[np.ndarray, List[str]]:
        """Build 2-3D orthonormal subspace: prev_step + momentum + 1 fresh orthogonal probe."""
        cols: List[np.ndarray] = []
        tags: List[str] = []

        def try_add(vec: Optional[np.ndarray], tag: str, tol: float) -> bool:
            if vec is None:
                return False
            nrm = float(np.linalg.norm(vec))
            if nrm <= 1e-12:
                return False
            w = vec / nrm
            for c in cols:
                w = w - np.dot(c, w) * c
            res = float(np.linalg.norm(w))
            if res >= tol:
                cols.append(w / res)
                tags.append(tag)
                return True
            return False

        try_add(prev_step, "prev_step", 1e-6)

        if len(cols) < self.cfg.max_subspace_dim - 1:
            added_mom = try_add(grad_mom, "momentum", self.cfg.subspace_orth_tol)
            if not added_mom:
                try_add(step_mom, "momentum", self.cfg.subspace_orth_tol)

        target_dim = min(self.dim, max(2, len(cols) + 1), self.cfg.max_subspace_dim)
        attempts = 0
        while len(cols) < target_dim and attempts < 16:
            attempts += 1
            rand_v = self.rng.standard_normal(self.dim)
            if try_add(rand_v, "fresh", 0.1):
                if any(t != "fresh" for t in tags) and len(cols) >= 2:
                    break

        V = np.column_stack(cols)
        return V, tags

    def _lbfgs_two_loop(
        self,
        grad: np.ndarray,
        s_hist: List[np.ndarray],
        y_hist: List[np.ndarray],
        gamma_bb: float,
    ) -> np.ndarray:
        """Compute -H_k * grad via L-BFGS(m=2) two-loop recursion."""
        q = grad.copy()
        m = len(s_hist)
        if m == 0:
            return -gamma_bb * q
        alphas = [0.0] * m
        rhos = [0.0] * m
        for i in range(m - 1, -1, -1):
            sy = float(np.dot(s_hist[i], y_hist[i]))
            rho = 1.0 / sy
            rhos[i] = rho
            a = rho * float(np.dot(s_hist[i], q))
            alphas[i] = a
            q = q - a * y_hist[i]
        r = gamma_bb * q
        for i in range(m):
            b = rhos[i] * float(np.dot(y_hist[i], r))
            r = r + s_hist[i] * (alphas[i] - b)
        return -r

    def _solve_safe_subspace_step(
        self,
        V: np.ndarray,
        g_f_sub: np.ndarray,
        c_lbfgs: np.ndarray,
        gamma_bb: float,
        tr_radius: float,
    ) -> Tuple[np.ndarray, float]:
        """Solve 2-3D safe trust-region subproblem with automatic boundary sliding."""
        k = V.shape[1]
        inv_gamma = 1.0 / max(gamma_bb, 1e-8)

        def model_val(c: np.ndarray) -> float:
            return float(np.dot(g_f_sub, c)) + 0.5 * inv_gamma * float(np.dot(c, c))

        c_unc = c_lbfgs.copy()
        nrm_unc = float(np.linalg.norm(c_unc))
        if nrm_unc > tr_radius:
            c_unc *= tr_radius / nrm_unc

        if nrm_unc > 1e-14:
            dx_unc = V @ c_unc
            ok, u_val = self.certifier.is_safe(self.certifier.x_m + dx_unc)
            if ok and model_val(c_unc) < 0.0:
                return c_unc, u_val

        cand_dirs: List[np.ndarray] = []
        if nrm_unc > 1e-14:
            cand_dirs.append(c_unc / nrm_unc)
        nrm_gf = float(np.linalg.norm(g_f_sub))
        if nrm_gf > 1e-14:
            neg_gf = -g_f_sub / nrm_gf
            cand_dirs.append(neg_gf)
        else:
            neg_gf = np.zeros(k)

        g_g_sub = self.certifier.estimate_g_grad_in_subspace(V)
        if g_g_sub is not None and float(np.linalg.norm(g_g_sub)) > 1e-12:
            n_g = g_g_sub / float(np.linalg.norm(g_g_sub))
            cand_dirs.append(-n_g)

            base_d = c_unc / nrm_unc if nrm_unc > 1e-14 else neg_gf
            tang = base_d - float(np.dot(base_d, n_g)) * n_g
            nrm_tang = float(np.linalg.norm(tang))
            if nrm_tang > 1e-10:
                t_unit = tang / nrm_tang
                for eta in (0.0, 0.05, 0.12, 0.25, 0.45, 0.70, 0.90):
                    d_mix = np.sqrt(max(0.0, 1.0 - eta * eta)) * t_unit - eta * n_g
                    cand_dirs.append(d_mix)
            if nrm_gf > 1e-14:
                for w in (0.2, 0.5, 0.8):
                    d_mix = (1.0 - w) * base_d - w * n_g
                    if float(np.linalg.norm(d_mix)) > 1e-10:
                        cand_dirs.append(d_mix / float(np.linalg.norm(d_mix)))

        best_c = np.zeros(k, dtype=np.float64)
        best_q = 0.0
        best_u = self.certifier.g_bar_m

        for u_sub in cand_dirs:
            nrm_u = float(np.linalg.norm(u_sub))
            if nrm_u <= 1e-12:
                continue
            u_sub = u_sub / nrm_u
            d_full = V @ u_sub
            t_max = self.certifier.max_safe_step(d_full, max_step=tr_radius)
            if t_max <= 1e-14:
                continue
            slope = float(np.dot(g_f_sub, u_sub))
            if slope < 0.0:
                t_opt = min(t_max, -slope / inv_gamma)
                for t_try in (t_opt, t_max):
                    c_try = t_try * u_sub
                    q_try = model_val(c_try)
                    if q_try < best_q:
                        ok, u_val = self.certifier.is_safe(self.certifier.x_m + V @ c_try)
                        if ok:
                            best_c = c_try
                            best_q = q_try
                            best_u = u_val

        return best_c, best_u

    def optimize(
        self,
        oracle: Callable[[np.ndarray], Tuple[float, float]],
        x0: np.ndarray,
        budget: int,
        x0_g_upper: Optional[float] = None,
    ) -> Dict[str, object]:
        """Run Safe-ZO v6.1 for up to `budget` total oracle queries (including x0)."""
        x_m = np.asarray(x0, dtype=np.float64).copy()
        history: List[OracleQuery] = []

        f0, g0 = oracle(x_m)
        g0_up = float(g0 + self.cfg.eps_g)
        if x0_g_upper is not None:
            g0_up = min(g0_up, float(x0_g_upper))
        q_m = OracleQuery(
            x=x_m.copy(),
            f_tilde=float(f0),
            g_tilde=float(g0),
            g_upper=g0_up,
            g_lower=float(min(g0 - self.cfg.eps_g, g0_up)),
        )
        self.archive.add(q_m)
        history.append(q_m)

        best_q = q_m
        prev_q: Optional[OracleQuery] = None
        prev_step: Optional[np.ndarray] = None
        step_mom = np.zeros(self.dim, dtype=np.float64)
        grad_mom = np.zeros(self.dim, dtype=np.float64)
        inward_est = np.zeros(self.dim, dtype=np.float64)

        s_hist: List[np.ndarray] = []
        y_hist: List[np.ndarray] = []
        gamma_bb = 0.25
        curv_initialized = False
        prev_grad_est: Optional[np.ndarray] = None
        prev_grad_V: Optional[np.ndarray] = None
        prev_sigma_f: float = 0.0

        tr_radius = float(self.cfg.init_tr_radius)
        r_star = self.archive.r_star
        stalls = 0
        outer_iters = 0
        max_outer = max(4 * budget, 32)

        def push_lbfgs_pair(s_v: np.ndarray, y_v: np.ndarray) -> None:
            s_hist.append(s_v.copy())
            y_hist.append(y_v.copy())
            if len(s_hist) > self.cfg.lbfgs_memory:
                s_hist.pop(0)
                y_hist.pop(0)

        while len(history) < budget and outer_iters < max_outer:
            outer_iters += 1
            hist_before = len(history)

            V, tags = self._build_subspace(prev_step, step_mom, grad_mom)
            self.certifier.update_anchor(
                x_m=q_m.x,
                g_tilde_m=q_m.g_tilde,
                u_prev_m=q_m.g_upper,
                archive=self.archive,
                preferred_subspace=V,
            )

            blind_boundary = (
                self.certifier.ball_radius() < 0.45 * r_star
                and (self.certifier.D.shape[1] < 2 or self.certifier.slack < 4.0 * self.cfg.eps_g)
            )
            if blind_boundary:
                r_ball = self.certifier.ball_radius()
                if r_ball > 1e-12:
                    if float(np.linalg.norm(inward_est)) > 1e-10 and self.rng.random() < 0.75:
                        probe_dir = inward_est / float(np.linalg.norm(inward_est))
                    else:
                        probe_dir = self.rng.standard_normal(self.dim)
                        probe_dir /= max(float(np.linalg.norm(probe_dir)), 1e-12)

                    moved_inward = False
                    for sign in (1.0, -1.0):
                        if len(history) >= budget:
                            break
                        h = self.certifier.max_safe_step(sign * probe_dir, max_step=r_ball)
                        if h <= 1e-12:
                            continue
                        x_p = q_m.x + (sign * h) * probe_dir
                        ok, u_p = self.certifier.is_safe(x_p)
                        if not ok:
                            continue
                        q_p = self._safe_eval(oracle, x_p, u_p, history)
                        if q_p.f_tilde < best_q.f_tilde:
                            best_q = q_p
                        dg_dir = (q_p.g_tilde - q_m.g_tilde) / h
                        inward_est = 0.8 * inward_est - 0.2 * dg_dir * (sign * probe_dir)
                        if q_p.g_upper < q_m.g_upper - 1e-12:
                            prev_q = q_m
                            prev_step = q_p.x - q_m.x
                            q_m = q_p
                            moved_inward = True
                            break
                    if not moved_inward:
                        inward_est *= 0.5
                if len(history) == hist_before:
                    stalls += 1
                    if stalls >= 3 and len(history) > 1:
                        safest_hist = min(history, key=lambda item: item.g_upper)
                        if safest_hist.g_upper < q_m.g_upper - 1e-12:
                            q_m = safest_hist
                            prev_q = None
                            prev_step = None
                    if stalls >= 15:
                        break
                else:
                    stalls = 0
                continue

            k = V.shape[1]
            g_f_sub = np.zeros(k, dtype=np.float64)
            sigma_f_sq = 0.0
            valid_mask = np.zeros(k, dtype=bool)
            best_probe_q: Optional[OracleQuery] = None

            r_probe_target = max(
                r_star,
                2.0 * np.sqrt(max(self.cfg.eps_f, 1e-12) / max(self.cfg.L_g, 1e-12)),
            )
            r_probe_target = min(r_probe_target, 0.5 * tr_radius, 0.25)

            for j in range(k):
                if len(history) >= budget:
                    break
                v_j = V[:, j]

                if tags[j] == "prev_step" and prev_q is not None:
                    step_len = float(np.linalg.norm(q_m.x - prev_q.x))
                    if step_len >= 0.1 * r_star:
                        avg_slope = (q_m.f_tilde - prev_q.f_tilde) / step_len
                        if prev_grad_est is not None:
                            g_prev_dir = float(np.dot(prev_grad_est, v_j))
                            g_f_sub[j] = 2.0 * avg_slope - g_prev_dir
                        else:
                            g_f_sub[j] = avg_slope
                        sigma_f_sq += (2.0 * self.cfg.eps_f / step_len) ** 2
                        valid_mask[j] = True
                        continue

                if tags[j] == "momentum" and float(np.linalg.norm(grad_mom)) > 1e-10:
                    g_f_sub[j] = float(np.dot(grad_mom, v_j))
                    sigma_f_sq += (2.0 * self.cfg.eps_f / max(r_probe_target, 1e-3)) ** 2
                    valid_mask[j] = True
                    continue

                t_pos = self.certifier.max_safe_step(v_j, max_step=r_probe_target)
                t_neg = self.certifier.max_safe_step(-v_j, max_step=r_probe_target)
                if t_pos >= t_neg and t_pos > 1e-12:
                    sign, h = 1.0, t_pos
                elif t_neg > 1e-12:
                    sign, h = -1.0, t_neg
                else:
                    continue

                x_probe = q_m.x + (sign * h) * v_j
                ok, u_probe = self.certifier.is_safe(x_probe)
                if not ok:
                    continue

                q_p = self._safe_eval(oracle, x_probe, u_probe, history)
                if q_p.f_tilde < best_q.f_tilde:
                    best_q = q_p
                if best_probe_q is None or q_p.f_tilde < best_probe_q.f_tilde:
                    best_probe_q = q_p

                g_f_sub[j] = (q_p.f_tilde - q_m.f_tilde) / (sign * h)
                sigma_f_sq += (2.0 * self.cfg.eps_f / h) ** 2
                valid_mask[j] = True

            self.certifier.update_anchor(
                x_m=q_m.x,
                g_tilde_m=q_m.g_tilde,
                u_prev_m=q_m.g_upper,
                archive=self.archive,
                preferred_subspace=V,
            )

            if len(history) >= budget:
                break

            sigma_f = float(np.sqrt(sigma_f_sq))
            g_f_full = V @ g_f_sub

            if float(np.linalg.norm(g_f_sub)) > 1.2 * sigma_f:
                beta = self.cfg.momentum_beta
                grad_mom_perp = grad_mom - V @ (V.T @ grad_mom)
                grad_mom = beta * grad_mom_perp + g_f_full

            if (
                prev_step is not None
                and prev_grad_est is not None
                and prev_grad_V is not None
                and valid_mask[0]
            ):
                s_vec = prev_step
                s_norm = float(np.linalg.norm(s_vec))
                if s_norm > 1e-10:
                    u_s = s_vec / s_norm
                    dg_s = float(np.dot(g_f_full - prev_grad_est, u_s))
                    y_vec = dg_s * u_s
                    if k >= 2 and valid_mask[1]:
                        v2 = V[:, 1]
                        if float(np.linalg.norm(prev_grad_V.T @ v2)) >= 0.9:
                            y_vec = y_vec + float(np.dot(g_f_full - prev_grad_est, v2)) * v2

                    sy = float(np.dot(s_vec, y_vec))
                    yy = float(np.dot(y_vec, y_vec))
                    y_norm = float(np.sqrt(yy))
                    sigma_y = sigma_f + prev_sigma_f

                    if (
                        sy > self.cfg.curv_snr_mult * s_norm * sigma_y
                        and sy > self.cfg.curv_cos_min * s_norm * y_norm
                        and yy > 1e-16
                    ):
                        bb_cand = float(np.clip(sy / yy, self.cfg.bb_min, self.cfg.bb_max))
                        gamma_bb = bb_cand if not curv_initialized else (0.4 * gamma_bb + 0.6 * bb_cand)
                        curv_initialized = True
                        push_lbfgs_pair(s_vec, y_vec)

            p_lbfgs = self._lbfgs_two_loop(g_f_full, s_hist, y_hist, gamma_bb)
            c_lbfgs = V.T @ p_lbfgs
            denom_desc = float(np.linalg.norm(g_f_sub) * np.linalg.norm(c_lbfgs))
            if denom_desc <= 1e-15 or float(np.dot(g_f_sub, c_lbfgs)) >= -1e-8 * denom_desc:
                c_lbfgs = -gamma_bb * g_f_sub

            c_step, u_trial = self._solve_safe_subspace_step(
                V=V,
                g_f_sub=g_f_sub,
                c_lbfgs=c_lbfgs,
                gamma_bb=gamma_bb,
                tr_radius=tr_radius,
            )

            accepted = False
            curv_updated = False
            step_norm = float(np.linalg.norm(c_step))
            if step_norm > 1e-12 and len(history) < budget:
                dx_trial = V @ c_step
                x_trial = q_m.x + dx_trial
                ok, u_trial = self.certifier.is_safe(x_trial)
                if ok:
                    q_trial = self._safe_eval(oracle, x_trial, u_trial, history)
                    if q_trial.f_tilde < best_q.f_tilde:
                        best_q = q_trial

                    slope_c = float(np.dot(g_f_sub, c_step))
                    act_drop = q_m.f_tilde - q_trial.f_tilde
                    lin_drop = -slope_c
                    quad_excess = (q_trial.f_tilde - q_m.f_tilde) - slope_c
                    noise_gate = max(self.cfg.curv_snr_mult * self.cfg.eps_f, step_norm * sigma_f, 1e-8)
                    if quad_excess > noise_gate:
                        L_dir = 2.0 * quad_excess / (step_norm * step_norm)
                        gamma_dir = float(np.clip(1.0 / L_dir, self.cfg.bb_min, self.cfg.bb_max))
                        gamma_bb = gamma_dir if not curv_initialized else (0.3 * gamma_bb + 0.7 * gamma_dir)
                        curv_initialized = True
                        curv_updated = True
                        push_lbfgs_pair(dx_trial, L_dir * dx_trial)
                    elif act_drop > 0.65 * lin_drop and lin_drop > 2.0 * self.cfg.eps_f:
                        gamma_bb = min(self.cfg.bb_max, 1.6 * gamma_bb)
                        curv_updated = True

                    q_cand = q_trial
                    if (
                        q_trial.f_tilde >= q_m.f_tilde
                        and slope_c < 0.0
                        and quad_excess > 1e-12
                        and len(history) < budget
                    ):
                        alpha_opt = float(np.clip(-slope_c / (2.0 * quad_excess), 0.01, 0.5))
                        x_back = q_m.x + alpha_opt * dx_trial
                        ok_bk, u_bk = self.certifier.is_safe(x_back)
                        if ok_bk:
                            q_back = self._safe_eval(oracle, x_back, u_bk, history)
                            if q_back.f_tilde < best_q.f_tilde:
                                best_q = q_back
                            if q_back.f_tilde < q_cand.f_tilde:
                                q_cand = q_back
                    elif (
                        self.cfg.enable_boost
                        and len(history) < budget
                        and lin_drop > max(2.0 * self.cfg.eps_f, 1e-6)
                        and act_drop > 0.75 * lin_drop
                    ):
                        t_boost_max = self.certifier.max_safe_step(
                            dx_trial, max_step=self.cfg.boost_factor * step_norm
                        )
                        if t_boost_max >= 1.25 * step_norm:
                            x_boost = q_m.x + (t_boost_max / step_norm) * dx_trial
                            ok_b, u_boost = self.certifier.is_safe(x_boost)
                            if ok_b:
                                q_boost = self._safe_eval(oracle, x_boost, u_boost, history)
                                if q_boost.f_tilde < best_q.f_tilde:
                                    best_q = q_boost
                                if q_boost.f_tilde < q_cand.f_tilde:
                                    q_cand = q_boost
                                    gamma_bb = min(self.cfg.bb_max, 1.5 * gamma_bb)

                    if q_cand.f_tilde < q_m.f_tilde:
                        prev_q = q_m
                        prev_step = q_cand.x - q_m.x
                        prev_grad_est = g_f_full.copy()
                        prev_grad_V = V.copy()
                        prev_sigma_f = sigma_f
                        beta = self.cfg.momentum_beta
                        step_mom = beta * step_mom + (1.0 - beta) * prev_step
                        q_m = q_cand
                        tr_radius = min(self.cfg.max_tr_radius, 1.4 * tr_radius)
                        accepted = True

            if not accepted and best_probe_q is not None and best_probe_q.f_tilde < q_m.f_tilde:
                prev_q = q_m
                prev_step = best_probe_q.x - q_m.x
                prev_grad_est = g_f_full.copy()
                prev_grad_V = V.copy()
                prev_sigma_f = sigma_f
                beta = self.cfg.momentum_beta
                step_mom = beta * step_mom + (1.0 - beta) * prev_step
                q_m = best_probe_q
                accepted = True

            if not accepted:
                tr_radius = max(self.cfg.min_tr_radius, 0.5 * tr_radius)
                if not curv_updated:
                    gamma_bb = max(self.cfg.bb_min, 0.7 * gamma_bb)

            if len(history) == hist_before:
                stalls += 1
                if stalls >= 3 and len(history) > 1:
                    safest_hist = min(history, key=lambda item: item.g_upper)
                    if safest_hist.g_upper < q_m.g_upper - 1e-12:
                        q_m = safest_hist
                        prev_q = None
                        prev_step = None
                if stalls >= 15:
                    break
            else:
                stalls = 0

        return {
            "x_best": best_q.x.copy(),
            "f_best_tilde": best_q.f_tilde,
            "x_final": q_m.x.copy(),
            "f_final_tilde": q_m.f_tilde,
            "queries": len(history),
            "history": history,
        }


class SafeLineSearch1DBaseline:
    """Pure 1D Safe Line Search baseline using the exact same deterministic certifier."""

    def __init__(self, dim: int, config: SafeZOConfig) -> None:
        self.dim = int(dim)
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.archive = SafeArchive(
            dim=self.dim,
            L_g=config.L_g,
            eps_g=config.eps_g,
            mgs_tol=config.mgs_tol,
            max_basis=config.max_archive_basis,
        )
        self.certifier = SafeTrustRegionCertifier(
            tau=config.tau,
            tau_eps=config.tau_eps,
            L_g=config.L_g,
            M_g=config.M_g,
            eps_g=config.eps_g,
            boundary_shrink=config.boundary_shrink,
        )

    def _safe_eval(
        self,
        oracle: Callable[[np.ndarray], Tuple[float, float]],
        x: np.ndarray,
        u_cert: float,
        history: List[OracleQuery],
    ) -> OracleQuery:
        if u_cert > self.certifier.tau_safe + 1e-15:
            raise RuntimeError("Baseline attempted uncertified query")
        f_tilde, g_tilde = oracle(x)
        g_upper = float(min(g_tilde + self.cfg.eps_g, u_cert))
        g_lower = float(min(g_tilde - self.cfg.eps_g, g_upper))
        q = OracleQuery(
            x=x.copy(),
            f_tilde=float(f_tilde),
            g_tilde=float(g_tilde),
            g_upper=g_upper,
            g_lower=g_lower,
        )
        self.archive.add(q)
        history.append(q)
        return q

    def optimize(
        self,
        oracle: Callable[[np.ndarray], Tuple[float, float]],
        x0: np.ndarray,
        budget: int,
        x0_g_upper: Optional[float] = None,
    ) -> Dict[str, object]:
        x_m = np.asarray(x0, dtype=np.float64).copy()
        history: List[OracleQuery] = []

        f0, g0 = oracle(x_m)
        g0_up = float(g0 + self.cfg.eps_g)
        if x0_g_upper is not None:
            g0_up = min(g0_up, float(x0_g_upper))
        q_m = OracleQuery(
            x=x_m.copy(),
            f_tilde=float(f0),
            g_tilde=float(g0),
            g_upper=g0_up,
            g_lower=float(min(g0 - self.cfg.eps_g, g0_up)),
        )
        self.archive.add(q_m)
        history.append(q_m)
        best_q = q_m
        step_size = float(self.cfg.init_tr_radius)
        r_star = self.archive.r_star
        stalls = 0
        outer_iters = 0
        max_outer = max(4 * budget, 32)

        while len(history) < budget and outer_iters < max_outer:
            outer_iters += 1
            hist_before = len(history)

            self.certifier.update_anchor(
                x_m=q_m.x,
                g_tilde_m=q_m.g_tilde,
                u_prev_m=q_m.g_upper,
                archive=self.archive,
            )
            u = self.rng.standard_normal(self.dim)
            u /= max(float(np.linalg.norm(u)), 1e-12)

            r_probe = min(max(r_star, 1e-2), 0.25 * step_size)
            t_pos = self.certifier.max_safe_step(u, max_step=r_probe)
            t_neg = self.certifier.max_safe_step(-u, max_step=r_probe)
            if t_pos >= t_neg and t_pos > 1e-12:
                sign, h = 1.0, t_pos
            elif t_neg > 1e-12:
                sign, h = -1.0, t_neg
            else:
                step_size = max(self.cfg.min_tr_radius, 0.5 * step_size)
                stalls += 1
                if stalls >= 15:
                    break
                continue

            x_p = q_m.x + (sign * h) * u
            ok, u_p = self.certifier.is_safe(x_p)
            if not ok:
                stalls += 1
                if stalls >= 15:
                    break
                continue
            q_p = self._safe_eval(oracle, x_p, u_p, history)
            if q_p.f_tilde < best_q.f_tilde:
                best_q = q_p

            if len(history) >= budget:
                break

            g_dir = (q_p.f_tilde - q_m.f_tilde) / (sign * h)
            d_desc = -u if g_dir > 0.0 else u

            t_safe = self.certifier.max_safe_step(d_desc, max_step=step_size)
            accepted = False
            if t_safe > 1e-12:
                x_t = q_m.x + t_safe * d_desc
                ok_t, u_t = self.certifier.is_safe(x_t)
                if ok_t:
                    q_t = self._safe_eval(oracle, x_t, u_t, history)
                    if q_t.f_tilde < best_q.f_tilde:
                        best_q = q_t
                    if q_t.f_tilde < q_m.f_tilde:
                        q_m = q_t
                        step_size = min(self.cfg.max_tr_radius, 1.3 * step_size)
                        accepted = True

            if not accepted and q_p.f_tilde < q_m.f_tilde:
                q_m = q_p
                accepted = True

            if not accepted:
                step_size = max(self.cfg.min_tr_radius, 0.5 * step_size)

            stalls = stalls + 1 if len(history) == hist_before else 0
            if stalls >= 15:
                break

        return {
            "x_best": best_q.x.copy(),
            "f_best_tilde": best_q.f_tilde,
            "x_final": q_m.x.copy(),
            "f_final_tilde": q_m.f_tilde,
            "queries": len(history),
            "history": history,
        }
