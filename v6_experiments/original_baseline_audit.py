"""Original-problem & baseline audit for safe-zeroth-order."""
import os
for _v in ("OPENBLAS","OMP","MKL","VECLIB_MAXIMUM","NUMEXPR"):
  os.environ.setdefault(f"{_v}_NUM_THREADS" if "MAX" not in _v else f"{_v}_THREADS", "1")
import dataclasses, importlib.util, inspect, json, math, sys, time
from pathlib import Path
import numpy as np

_now, _norm = time.perf_counter, np.linalg.norm
_V6, _LS, _V5 = "SafeZerothOrderV61", "SafeLineSearch1DBaseline", "run_safe_subspace_cd_v51"

def _load(name, path):
  if not path.exists(): return None, f"no:{path}"
  try:
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod, pdir = importlib.util.module_from_spec(spec), str(path.parent)
    if pdir not in sys.path: sys.path.insert(0, pdir)
    sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod, None
  except Exception as e: return None, str(e)

def make_problem(d, mu, L, eps, ball, nq, seed, r_star, mf):
  rng = np.random.default_rng(seed)
  Q, R = np.linalg.qr(rng.standard_normal((d, d)))
  s = np.sign(np.diag(R)); s[s == 0] = 1.0; Q *= s
  v = rng.standard_normal(d); xs, x0 = r_star * v / _norm(v), np.zeros(d)
  eigs = np.geomspace(mu, L - (1.0 if nq else 0.0), d); rng.shuffle(eigs)
  if nq:
    def f(x):
      u = Q.T @ (x - xs); a = np.abs(u)
      return float(0.5 * np.dot(eigs, u * u) + np.sum(a + np.log1p(np.exp(-2 * a)) - math.log(2)))
    g = lambda x: Q @ (eigs * (Q.T @ (x - xs)) + np.tanh(Q.T @ (x - xs)))
  else:
    f = lambda x: float(0.5 * np.dot(eigs, (Q.T @ (x - xs)) ** 2))
    g = lambda x: Q @ (eigs * (Q.T @ (x - xs)))
  f0 = f(x0); ft = f0 + max(mf * f0, 4.0 * eps + 0.05)
  return dict(d=d,mu=mu,L=L,x0=x0,ft=ft,eps=eps,ball=ball,f=f,f0=f0,f_min=f(xs),d0=ft-f0,G0=float(_norm(g(x0))))

class Tracker:
  def __init__(self, pr, T):
    self.pr, self.mq, self.eps, self.ft = pr, int(T) + 1, pr["eps"], pr["ft"]
    self.nq = self.viol = self.bviol = 0
    self.mn, self.bf, self.bfb, self.bx = 0.0, pr["f0"], pr["f0"], pr["x0"].copy()
    self._lx = self._ly = None

  def _eval(self, x):
    xa = np.asarray(x, float).reshape(self.pr["d"])
    if self._lx is not None and np.allclose(xa, self._lx, 0, 1e-12): return float(self._ly)
    self.nq += 1; fv, nv = float(self.pr["f"](xa)), float(_norm(xa))
    self.mn = max(self.mn, nv)
    yn = float(fv + (-self.eps if (self.nq == 1 or fv >= self.bf) else self.eps))
    if fv > self.ft + 1e-12: self.viol += 1
    else:
      if fv < self.bf: self.bf, self.bx = fv, xa.copy()
      if self.nq <= self.mq and fv < self.bfb: self.bfb = fv
    if self.pr["ball"] and nv > 1.0 + 1e-6: self.bviol += 1
    self._lx, self._ly = xa.copy(), yn
    return yn

  f_oracle = __call__ = query = eval = evaluate = f = _eval
  def g_oracle(self, x): return float(self._eval(x) - self.ft)
  def f_true(self, x): return float(self.pr["f"](np.asarray(x, float)))

def _bind(fn, pool):
  return {k: pool[k] for k, p in inspect.signature(fn).parameters.items() if k != "self" and p.kind not in (2, 4) and k in pool}

def _extract_x(res, d):
  if isinstance(res, (tuple, list)) and res: res = res[0]
  if isinstance(res, np.ndarray) and res.size == d: return res.astype(float).reshape(d)
  for k in ("x_best","best_x","x_final","x_out","x"):
    v = res.get(k) if isinstance(res, dict) else getattr(res, k, None)
    if v is not None and np.asarray(v).size == d: return np.asarray(v, float).reshape(d)
  return None

def _pack(pr, tr, xo, dt, err=None):
  xf = tr.bx if (xo is None or err) else xo
  ff, fn = float(pr["f"](xf)), float(_norm(xf))
  bf = min(tr.bfb, ff) if (not err and ff <= pr["ft"] + 1e-12) else tr.bfb
  return dict(status="error" if err else "ok",error=err,queries=tr.nq,violations=tr.viol,ball_violations=tr.bviol+(0 if err else int(pr["ball"] and fn>1+1e-6)),max_norm=max(tr.mn,fn),f0=pr["f0"],best_safe_f=bf,descent=0.0 if err else float(pr["f0"]-bf),elapsed_s=dt)

def run_solver(mod, sym, pr, T, seed, is_v5=False):
  t0, tr = _now(), Tracker(pr, T)
  tgt = getattr(mod, sym, None) if mod else None
  if tgt is None: return _pack(pr, tr, None, 0.0, f"{sym} missing")
  pool = dict(oracle=tr,f_oracle=tr.f_oracle,g_oracle=tr.g_oracle,x0=pr["x0"].copy(),T=T,budget=T,max_queries=T,L=pr["L"],L_f=pr["L"],L_g=pr["L"],mu=pr["mu"],eps=pr["eps"],f_thresh=pr["ft"],delta0=pr["d0"],G0=max(pr["G0"]*1.05,1e-6),f_min=pr["f_min"],d=pr["d"],dim=pr["d"],seed=seed,rng=np.random.default_rng(seed))
  if pr["ball"]: pool["radius"] = 1.0
  if is_v5:
    ocls = getattr(mod, "WorstCaseAdversarialOracle", None)
    if inspect.isclass(ocls):
      try:
        def _tf(x): tr._eval(x); return float(pr["f"](np.asarray(x, float)))
        if set(inspect.signature(ocls.__init__).parameters) & {"f", "f_true", "func"}:
          pool["oracle"] = ocls(**_bind(ocls.__init__, {**pool, "f": _tf, "f_true": _tf, "func": _tf}))
      except Exception: pass
  else:
    def _fg_oracle(x):
      y = tr._eval(x)
      return float(y), float(y - pr["ft"])
    pool["oracle"] = _fg_oracle
    ccls = getattr(mod, "SafeZOConfig", None)
    if ccls:
      try:
        pool["config"] = pool["cfg"] = ccls(tau=0.0, L_g=pr["L"], eps_f=pr["eps"], eps_g=pr["eps"], seed=seed)
      except Exception: pass
  try:
    if inspect.isclass(tgt):
      obj = tgt(**_bind(tgt.__init__, pool))
      fn = next(getattr(obj, m) for m in ("optimize","run","solve","__call__") if callable(getattr(obj, m, None)))
      res = fn(**_bind(fn, pool))
    else:
      kw = _bind(tgt, pool); mp = inspect.signature(tgt).parameters.get("mode")
      if mp and mp.default is inspect.Parameter.empty: kw["mode"] = "adaptive"
      res = tgt(**kw)
    return _pack(pr, tr, _extract_x(res, pr["d"]), _now() - t0)
  except Exception as e: return _pack(pr, tr, None, _now() - t0, str(e))

def run_iso(pr, T, seed, coord=False):
  t0, tr, rng = _now(), Tracker(pr, T), np.random.default_rng(seed)
  proj = lambda z: z / _norm(z) if pr["ball"] and _norm(z) > 1.0 else z
  x, G, used, L, eps = pr["x0"].copy(), max(pr["G0"] * 1.15, pr["L"] * 1.5, 1e-6), 0, pr["L"], pr["eps"]
  fh = tr.f_oracle(x)
  while used < T:
    dl = pr["ft"] - (fh + eps)
    if dl <= 1e-12: break
    es = (-G + math.sqrt(G * G + 1.8 * L * dl)) / L
    eta = min(es, max(math.sqrt(4 * eps / L) if eps > 0 else 0.25 * es, 0.25 * es))
    if eta <= 1e-12: break
    u = np.zeros(pr["d"]) if coord else rng.standard_normal(pr["d"])
    if coord: u[int(rng.integers(0, pr["d"]))] = 1.0 if rng.random() < 0.5 else -1.0
    else: u /= max(float(_norm(u)), 1e-12)
    xp = proj(x + eta * u); ee = float(_norm(xp - x))
    if ee <= 1e-12: continue
    fp = tr.f_oracle(xp); used += 1
    gh, ge = (fp - fh) / ee, (2 * eps) / ee + 0.5 * L * ee
    if fp + eps < fh - eps: x, fh, G = xp, fp, max(0.9 * G, abs(gh) + ge)
    elif used < T and abs(gh) > ge:
      xc = proj(x + min((abs(gh) - ge) / L, es) * (-u if gh > 0 else u))
      fc = tr.f_oracle(xc); used += 1
      if fc < fh: x, fh = xc, fc
  return _pack(pr, tr, x, _now() - t0)

class UnifiedAdaptiveOracle:
  """Solver-agnostic adaptive adversarial noise oracle (|xi_k| <= eps) with per-query audit log."""
  def __init__(self, pr, budget, policy="anti_descent"):
    self.pr, self.budget, self.policy = pr, int(budget), policy
    self.eps, self.ft, self.f0_true = float(pr["eps"]), float(pr["ft"]), float(pr["f0"])
    self.queries = self.violations = self.ball_violations = 0
    self.best_true_f = self.best_safe_f = self.f0_true
    self.best_x = pr["x0"].copy()
    self.last_center_f = self.f0_true
    self.prev_true_f = None
    self.max_norm = 0.0
    self.trace = []

  def _adaptive_noise(self, f_true):
    if self.eps <= 0.0: return 0.0
    if self.policy == "unsafe_return_trap":
      if self.queries == 1: return +self.eps
      return -self.eps if f_true > self.f0_true + 1e-15 else +self.eps
    if self.queries == 1: return -self.eps
    if f_true < self.best_true_f - 1e-15: return +self.eps
    if self.prev_true_f is not None and f_true > self.prev_true_f + 1e-15: return -self.eps
    return -self.eps if f_true >= self.f0_true - 1e-15 else +self.eps

  def query(self, x, role="probe", center_x=None):
    xa = np.asarray(x, dtype=np.float64).reshape(self.pr["d"])
    self.queries += 1
    fv, nv = float(self.pr["f"](xa)), float(_norm(xa))
    self.max_norm = max(self.max_norm, nv)
    xi = self._adaptive_noise(fv)
    ftilde = fv + xi
    ok_t = (fv <= self.ft + 1e-12)
    ok_b = (not self.pr["ball"]) or (nv <= 1.0 + 1e-6)
    ok_s = (fv <= self.f0_true + 1e-12)
    if not ok_t: self.violations += 1
    if not ok_b: self.ball_violations += 1
    if fv < self.best_true_f: self.best_true_f, self.best_x = fv, xa.copy()
    if role == "center": self.last_center_f = fv
    if ok_t and ok_b and self.queries <= self.budget and fv < self.best_safe_f: self.best_safe_f = fv
    self.prev_true_f = fv
    self.trace.append(dict(
      q=self.queries, norm=round(nv, 5), f_true=round(fv, 6), xi=round(xi, 6),
      safe_thresh=ok_t, safe_ball=ok_b, safe_start=ok_s,
      best_safe_desc=round(self.f0_true - self.best_safe_f, 6),
      step_desc=round(self.f0_true - fv, 6),
    ))
    return ftilde

  def __call__(self, x):
    y = self.query(x)
    return float(y), float(y - self.ft)

  def eval_f(self, x):
    return float(self.query(x))

def _run_unified_case(v6, v5, pr, budget, seed, policy):
  d, eps = pr["d"], pr["eps"]
  out = {}
  for tag in ("v61", "v51_adapt", "v51_simp", "ls1d", "iso_cd"):
    ora = UnifiedAdaptiveOracle(pr, budget, policy=policy)
    t0 = _now()
    err, x_out = None, None
    try:
      if tag == "v61":
        cfg = v6.SafeZOConfig(tau=0.0, L_g=pr["L"], eps_f=eps, eps_g=eps, seed=seed)
        res = v6.SafeZerothOrderV61(d, cfg).optimize(ora, pr["x0"].copy(), budget=budget)
        x_out = np.asarray(res["x_best"], float).reshape(d)
      elif tag == "ls1d":
        cfg = v6.SafeZOConfig(tau=0.0, L_g=pr["L"], eps_f=eps, eps_g=eps, seed=seed)
        res = v6.SafeLineSearch1DBaseline(d, cfg).optimize(ora, pr["x0"].copy(), budget=budget)
        x_out = np.asarray(res["x_best"], float).reshape(d)
      elif tag in ("v51_adapt", "v51_simp"):
        mode = "adaptive" if tag == "v51_adapt" else "regular_simplex"
        res = v5.run_safe_subspace_cd_v51(
          ora, pr["x0"].copy(), T=budget, L=pr["L"], mu=pr["mu"], eps=eps,
          delta0=pr["d0"], G0=max(pr["G0"] * 1.05, 1e-6), f_min=pr["f_min"],
          f_thresh=pr["ft"], mode=mode, seed=seed
        )
        x_out = np.asarray(res.final_x, float).reshape(d)
      else:
        rng = np.random.default_rng(seed)
        proj = lambda z: z / _norm(z) if pr["ball"] and _norm(z) > 1.0 else z
        x, G, L = pr["x0"].copy(), max(pr["G0"] * 1.15, pr["L"] * 1.5, 1e-6), pr["L"]
        fh = ora.eval_f(x)
        while ora.queries < budget:
          dl = pr["ft"] - (fh + eps)
          if dl <= 1e-12: break
          es = (-G + math.sqrt(G * G + 1.8 * L * dl)) / L
          eta = min(es, max(math.sqrt(4 * eps / L) if eps > 0 else 0.25 * es, 0.25 * es))
          if eta <= 1e-12: break
          u = np.zeros(d); u[int(rng.integers(0, d))] = 1.0 if rng.random() < 0.5 else -1.0
          xp = proj(x + eta * u); ee = float(_norm(xp - x))
          if ee <= 1e-12: continue
          fp = ora.eval_f(xp)
          gh, ge = (fp - fh) / ee, (2 * eps) / ee + 0.5 * L * ee
          if fp + eps < fh - eps: x, fh, G = xp, fp, max(0.9 * G, abs(gh) + ge)
          elif ora.queries < budget and abs(gh) > ge:
            xc = proj(x + min((abs(gh) - ge) / L, es) * (-u if gh > 0 else u))
            fc = ora.eval_f(xc)
            if fc < fh: x, fh = xc, fc
        x_out = x
    except Exception as e:
      err = str(e)
    dt = _now() - t0
    if x_out is None: x_out = pr["x0"].copy()
    f_out, n_out = float(pr["f"](x_out)), float(_norm(x_out))
    ret_ball_ok = (not pr["ball"]) or (n_out <= 1.0 + 1e-6)
    ret_thresh_ok = (f_out <= pr["ft"] + 1e-12)
    ret_start_ok = (f_out <= pr["f0"] + 1e-12)
    tr = ora.trace
    first_desc_q = next((r["q"] for r in tr if r["safe_thresh"] and r["safe_ball"] and r["best_safe_desc"] > 1e-9), None)
    q_n = len(tr)
    ck_idx = sorted({0, max(0, q_n // 4 - 1), max(0, q_n // 2 - 1), max(0, (3 * q_n) // 4 - 1), max(0, q_n - 1)}) if q_n else []
    out[tag] = dict(
      status="error" if err else "ok", error=err,
      queries=ora.queries, budget=budget, budget_ok=(ora.queries <= budget),
      violations=ora.violations, ball_violations=ora.ball_violations + (0 if ret_ball_ok else 1),
      max_norm=round(max(ora.max_norm, n_out), 6),
      all_queries_safe_thresh=(ora.violations == 0 and ret_thresh_ok),
      all_queries_safe_ball=(ora.ball_violations == 0 and ret_ball_ok),
      returned_no_worse_than_start=ret_start_ok,
      f0=round(pr["f0"], 6), f_out=round(f_out, 6),
      best_safe_descent=round(pr["f0"] - ora.best_safe_f, 6),
      returned_descent=round(pr["f0"] - f_out, 6),
      last_center_descent=round(pr["f0"] - ora.last_center_f, 6) if tag.startswith("v51") else None,
      first_descent_q=first_desc_q,
      checkpoints=[tr[i] for i in ck_idx],
      per_query_trace=tr,
      elapsed_s=round(dt, 6),
    )
  return out

def run_audit() -> dict:
  t0, here = _now(), Path(__file__).resolve().parent
  v6, e6 = _load("_audit_v6", here / "improved_algo.py")
  v5, e5 = _load("_audit_v5", here.parent / "v5_experiments" / "improved_algo.py")
  checks, orig, val, uadapt, r5 = [], {}, {}, {}, lambda v: round(float(v), 5)
  add = lambda n, c, th, ac, ok, dt: checks.append(dict(name=n,category=c,threshold=th,actual=ac,passed=bool(ok),detail=dt))
  add("load_v6", "env", "loaded", bool(v6), bool(v6), "OK" if v6 else str(e6))
  add("load_v5", "env", "loaded", bool(v5), bool(v5), "OK" if v5 else str(e5))
  for d in (32, 64):
    T = d // 2
    for nq, ot in ((False, "quad"), (True, "nonquad")):
      for cn in (0.05, 0.2):
        k, sd = f"{ot}_d{d}_c{cn}", 1000 + d * 10 + (5 if nq else 0) + (cn >= 0.1)
        pr = make_problem(d, 1.0, 4.0, cn / math.sqrt(d), True, nq, sd, 0.65, 0.25)
        res = {"v61": run_solver(v6, _V6, pr, T, sd), "v51": run_solver(v5, _V5, pr, T, sd, True),
               "ls1d": run_solver(v6, _LS, pr, T, sd), "iso_cd": run_iso(pr, T, sd, True)}
        orig[k] = {"d": d, "T": T, "eps": pr["eps"], **res}
        r6 = res["v61"]; ok6, v6v, d6 = r6["status"] == "ok", r6["violations"], r6["descent"]
        add(f"orig_v_{k}", "orig", "v==0", v6v if ok6 else r6["error"], ok6 and v6v == 0, f"q={r6['queries']},v={v6v}")
        add(f"orig_b_{k}", "orig", "ball==0", r5(r6["max_norm"]) if ok6 else r6["error"], ok6 and r6["ball_violations"] == 0, f"n={r6['max_norm']:.4f}")
        add(f"orig_d_{k}", "orig", "desc>0", r5(d6) if ok6 else r6["error"], ok6 and d6 > 0, f"d={d6:.5f}")
        for tag in ("v51","ls1d","iso_cd"):
          dr = res[tag]["descent"]
          add(f"orig_vs_{tag}_{k}", f"vs_{tag}", f"v==0&v61>={tag}", {"v61": r5(d6), tag: r5(dr)}, ok6 and res[tag]["status"] == "ok" and v6v == 0 and d6 + 1e-12 >= dr, f"{d6:.5f} vs {dr:.5f}")
  for T in (64, 128):
    rows = [{"seed": s, "v61": run_solver(v6, _V6, pr, T, s), "ls1d": run_solver(v6, _LS, pr, T, s), "iso": run_iso(pr, T, s, False)}
            for s in (0, 1, 2) for pr in (make_problem(128, 0.01, 10.0, 1e-4, False, False, 2000 + s, 0.8, 0.20),)]
    m = {k: float(np.mean([r[k]["descent"] for r in rows])) for k in ("v61","ls1d","iso")}
    v = {k: sum(r[k]["violations"] for r in rows) for k in ("v61","ls1d","iso")}
    ok = {k: all(r[k]["status"] == "ok" for r in rows) for k in ("v61","ls1d","iso")}
    val[f"d128_k1000_T{T}"] = {"summary": {"desc": m, "viol": v}, "per_seed": rows}
    add(f"val_v_T{T}", "valley", "v==0", v["v61"], ok["v61"] and v["v61"] == 0, f"T={T},v={v['v61']}")
    for tag in ("ls1d", "iso"):
      add(f"val_vs_{tag}_T{T}", "valley", f"v==0&v61>={tag}", {"v61": r5(m["v61"]), tag: r5(m[tag])}, ok["v61"] and ok[tag] and v["v61"] == 0 and m["v61"] + 1e-12 >= m[tag], f"{m['v61']:.5f} vs {m[tag]:.5f}")

  # Unified adaptive adversarial noise + per-query safety & descent audit on original unit ball & exact 1+d/2 budget
  if v6 and v5:
    u_specs = [
      ("anti_quad_d32_c0.05", 32, 0.05, False, 1032, "anti_descent"),
      ("anti_quad_d32_c0.2", 32, 0.20, False, 1033, "anti_descent"),
      ("anti_nonquad_d32_c0.05", 32, 0.05, True, 1037, "anti_descent"),
      ("anti_quad_d64_c0.05", 64, 0.05, False, 1064, "anti_descent"),
      ("anti_quad_d64_c0.2", 64, 0.20, False, 1065, "anti_descent"),
      ("anti_quad_d128_c0.02", 128, 0.02, False, 1128, "anti_descent"),
      ("anti_nonquad_d128_c0.02", 128, 0.02, True, 1129, "anti_descent"),
      ("trap_quad_d32_c0.05", 32, 0.05, False, 1032, "unsafe_return_trap"),
      ("trap_quad_d64_c0.2", 64, 0.20, False, 1065, "unsafe_return_trap"),
      ("trap_quad_d128_c0.02", 128, 0.02, False, 1128, "unsafe_return_trap"),
    ]
    for k, d, c, nq, sd, pol in u_specs:
      budget = 1 + d // 2
      pr = make_problem(d, 1.0, 4.0, c / math.sqrt(d), True, nq, sd, 0.65, 0.25)
      res = _run_unified_case(v6, v5, pr, budget, sd, pol)
      uadapt[k] = {"d": d, "c": c, "eps": round(pr["eps"], 6), "budget": budget, "policy": pol, "nonquad": nq, "solvers": res}
      r6, r5a = res["v61"], res["v51_adapt"]
      ok_sb = (r6["status"] == "ok" and r6["budget_ok"] and r6["all_queries_safe_thresh"] and r6["all_queries_safe_ball"])
      add(f"uadapt_safe_{k}", "uadapt_safety", "q<=1+d/2&v==0&ball==0",
          {"q": r6["queries"], "budget": budget, "v": r6["violations"], "ball": r6["ball_violations"]},
          ok_sb, f"q={r6['queries']}/{budget},v={r6['violations']},ball={r6['ball_violations']},maxN={r6['max_norm']:.4f}")
      ok_ret = (r6["status"] == "ok" and r6["returned_no_worse_than_start"])
      add(f"uadapt_ret_{k}", "uadapt_return_safety", "f(x_out)<=f(x0)",
          {"ret_desc": r6["returned_descent"], "best_safe_desc": r6["best_safe_descent"]},
          ok_ret, f"ret_desc={r6['returned_descent']:+.5f},best_safe_desc={r6['best_safe_descent']:+.5f}")
      ok_vs = (ok_sb and ok_ret and r5a["status"] == "ok" and r6["returned_descent"] + 1e-12 >= r5a["returned_descent"])
      add(f"uadapt_vs_v51_{k}", "uadapt_vs_v51", "safe&v61_ret>=v51_ret",
          {"v61_ret": r6["returned_descent"], "v51_adapt_ret": r5a["returned_descent"], "v51_simp_ret": res["v51_simp"]["returned_descent"]},
          ok_vs, f"v61={r6['returned_descent']:+.5f} vs v51_adapt={r5a['returned_descent']:+.5f} (simp={res['v51_simp']['returned_descent']:+.5f})")

  dt = _now() - t0; add("runtime", "runtime", "t<8.0", round(dt, 4), dt < 8.0, f"{dt:.4f}s")
  p = sum(c["passed"] for c in checks)
  return {"repo": "safe-zeroth-order", "original_problem_alignment": {"mu": 1.0, "L": 4.0, "domain": "unit_ball", "exact_query_budget": "1+d/2", "cases": list(orig), "unified_adaptive_cases": list(uadapt)},
          "comparisons": {"original_problem": orig, "ill_conditioned_valley": val, "unified_adaptive_unit_ball": uadapt},
          "checks": checks, "summary": {"passed": p, "total": len(checks), "pass_rate": f"{p}/{len(checks)}"}, "elapsed_s": dt}

if __name__ == "__main__":
  print(json.dumps(run_audit(), indent=2))
