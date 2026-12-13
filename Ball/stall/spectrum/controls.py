"""Auxiliary reduced and ambient COBYQA controls on paired Haar frames.

Run in this directory under work/env.sh with work/scipy_pkg on PYTHONPATH.
Use one process. Do not replace completed draws.
"""
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import minimize

D, BUDGET, REPS, SEED = 128, 64, 12, 1963411
RANKS = (18, D)
LAWS = ("exact", "alternating", "adverse", "midpoint")
RADII = (.02592,)


def frame(q, rep):
    rng = np.random.default_rng(SEED + rep)
    Q, R = np.linalg.qr(rng.normal(size=(D, q)))
    S = Q * np.sign(np.diag(R))
    assert np.max(np.abs(S.T @ S - np.eye(q))) < 2e-14
    return S


def trial(obj, radius, law, rep, rank):
    S = frame(obj.q, rep)
    star = np.asarray(obj.star)
    assert star.shape == (obj.q,) and np.linalg.norm(star) < 1.
    base = float(obj.phi(np.zeros((1, obj.q)))[0])
    optimum = .5 * obj.beta * (star @ star) + float(obj.phi(star[None, :])[0]) - base
    assert abs(optimum+radius)<2.e-13
    delta = 0. if law == "exact" else .02 / np.sqrt(D)
    offset = delta if law == "adverse" else 0.
    trace = []

    def value(x):
        # Clean value relative to the start. The offset cancels in every gap.
        w = x @ S[:rank]
        return .5 * obj.beta * (x @ x) + (float(obj.phi(w[None, :])[0]) - base)

    def read(v):
        j = len(trace)
        assert j <= BUDGET and v.shape == (rank,)
        x = v / max(1., np.linalg.norm(v))
        clean = value(x)
        if j == 0:
            assert np.all(x == 0.) and clean == 0.
            y = 0.
        elif law == "adverse":
            y = clean + offset - delta * np.sign(clean - 1.25 * (x @ x))
        elif law == "midpoint":
            y = clean-np.clip(clean-1.25*(x@x),-delta,delta)
        elif law == "alternating":
            y = clean + delta * (-1)**(j - 1)
        else:
            assert law == "exact"
            y = clean
        trace.append((float(y), clean, x))
        return float(y)

    result = minimize(read, np.zeros(rank), method="COBYQA",
                      options={"initial_tr_radius": .25, "maxfev": BUDGET + 1})
    assert result.nfev == len(trace) <= BUDGET + 1
    # No additional calls after termination. Incumbent uses only reported values.
    unused = BUDGET + 1 - result.nfev
    reports, clean, x = map(np.asarray, zip(*trace))
    best = int(np.argmin(reports))
    output = x[best] / max(1., np.linalg.norm(x[best]) / .99)
    change = value(output)
    gap = change - optimum

    # Recompute all sites and the final clean loss in the ambient model for audit.
    padded = np.pad(np.vstack([x, output]), ((0, 0), (0, D - rank)))
    norm2 = np.einsum("ij,ij->i", padded, padded)
    direct = .5 * obj.beta * norm2 + (obj.phi(padded @ S) - base)
    assert np.max(np.abs(direct - np.r_[clean, change])) < 5e-14
    assert norm2.max() <= 1. + 2e-14 and norm2[-1] <= .99**2 + 2e-14
    assert gap >= -1e-13 and reports[0] == 0.
    e = reports - clean - offset
    assert np.max(np.abs(e)) <= delta + 2e-14
    if law == "adverse":
        margin = direct[1:-1] - 1.25 * norm2[1:-1]
        assert np.max(e[1:] * margin + delta * np.abs(margin)) < 1e-14
        assert clean[best] <= 1e-13
    elif law == "midpoint":
        assert np.max(np.abs(e[1:]+np.clip(direct[1:-1]-1.25*norm2[1:-1],-delta,delta)))<1.e-13
    elif law == "alternating":
        assert np.max(np.abs(e[1:] - delta * (-1)**np.arange(result.nfev - 1))) < 2e-14
    else:
        assert clean[best] <= 1e-13
    row = dict(shape=obj.name, gap_scale=radius, law=law, rep=rep, rank=rank, gap=gap,
               origin=-optimum, change=change, regress=int(change > 1e-13),
               calls=len(trace)-1, unused=unused,
               status=result.status, best=best,
               report=reports[best], qmax=np.sqrt(norm2[:-1].max()), norm=np.sqrt(norm2[-1]),
               frame_sha256=sha256(S.tobytes()).hexdigest())
    if rank == D:
        assert len(trace) == BUDGET + 1
        assert np.array_equal(x[1:], .25 * np.eye(D)[:BUDGET])
    # Trailing NaNs identify unused readings. Zero-pad subspace coordinates.
    return (row, np.pad(padded[:-1], ((0, unused), (0, 0)), constant_values=np.nan),
            np.pad(reports, (0, unused), constant_values=np.nan),
            np.pad(clean, (0, unused), constant_values=np.nan), padded[-1])


def main():
    from panel import families
    assert not Path("coby.csv").exists() and not Path("coby_trace.npz").exists()
    print("NumPy", np.__version__, "SciPy", scipy.__version__, flush=True)
    start = perf_counter()
    rows, traces = [], []
    with Path("coby.csv").open("x", newline="") as out:
        for radius in RADII:
            objects = families(D,radius)
            assert len(objects) == 7
            for obj in objects:
                for law in LAWS:
                    for rank in RANKS:
                        for rep in range(REPS):
                            row, *trace = trial(obj, radius, law, rep, rank)
                            if not rows:
                                writer = csv.DictWriter(out, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            rows.append(row)
                            traces.append(trace)
                        out.flush()
                        cell = rows[-REPS:]
                        g = np.array([r["gap"] for r in cell])
                        print(f"{perf_counter()-start:.1f}s {obj.name} {radius} {law} rank={rank} "
                              f"mean={g.mean():.9g} p95={np.quantile(g,.95):.9g} "
                              f"max={g.max():.9g} regressions={sum(r['regress'] for r in cell)} "
                              f"max_change={max(r['change'] for r in cell):.9g} "
                              f"unused={sum(r['unused'] for r in cell)}", flush=True)
    assert len(rows) == len({(r["shape"],r["gap_scale"],r["law"],r["rep"],r["rank"]) for r in rows}) == 672
    x, reports, clean, output = map(np.stack, zip(*traces))
    np.savez_compressed("coby_trace.npz", x=x, reports=reports, clean=clean, output=output)
    print("rows", len(rows), "paid", sum(r["calls"] for r in rows),
          "unused", sum(r["unused"] for r in rows),
          "statuses", sorted({r["status"] for r in rows}),
          "qmax", max(r["qmax"] for r in rows), "outmax", max(r["norm"] for r in rows))


if __name__ == "__main__":
    main()
