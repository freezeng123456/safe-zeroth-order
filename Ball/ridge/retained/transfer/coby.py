"""Independent COBYQA control on the first 32 paired frames per case and law."""
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import minimize

from cases import cases, frames

D, RANK, BUDGET, DRAWS = 128, 18, 64, 32
LAWS = ('exact', 'history', 'sign')
FAMILIES = cases()
PAIRS = frames(DRAWS)


def trial(task):
    idx, law, draw = task
    case, near, g, p = FAMILIES[idx]
    delta = 0. if law == 'exact' else .02 / np.sqrt(D)
    offset = delta if law == 'history' else 0.
    frame = PAIRS[draw]
    S = frame[:RANK, :]
    log = []
    last = 0.

    def read(x):
        nonlocal last
        assert len(log) <= BUDGET and x.shape == (RANK,)
        x = x / max(1., np.linalg.norm(x))
        t, z = x @ S
        clean = float(.5 * (x @ x) + g(t, z))
        if not log:
            assert np.all(x == 0.) and clean == 0.
            report = 0.  # The first report is supplied without a paid call.
        elif law == 'history':
            report = clean + offset + (delta if clean <= last else -delta)
        elif law == 'sign':
            report = clean + delta * np.sign(t)
        else:
            assert law == 'exact'
            report = clean
        last = clean
        log.append((report, clean, x))
        return float(report)

    result = minimize(read, np.zeros(RANK), method='COBYQA',
                      options={'maxfev': BUDGET + 1, 'initial_tr_radius': .25})
    assert result.nfev == len(log) <= BUDGET + 1
    spare = BUDGET + 1 - len(log)
    for j in range(spare):
        read((.125 / (1 + j // RANK)) * np.eye(RANK)[j % RANK])
    assert len(log) == BUDGET + 1
    reports, clean, x = map(np.asarray, zip(*log))
    # Audit all paid calls in ambient space, including the error law and radius.
    padded = np.pad(x, ((0, 0), (0, D - RANK)))
    t, z = (padded @ frame).T
    radii = np.linalg.norm(padded, axis=1)
    assert radii.max() <= 1. + 1e-13
    audit = .5 * radii**2 + g(t, z)
    assert np.max(np.abs(audit - clean)) < 2e-14
    assert np.max(np.abs(reports - clean - offset)) <= delta + 2e-14
    if law == 'history':
        expected = clean[1:] + np.where(np.diff(clean) <= 0., 2 * delta, 0.)
    elif law == 'sign':
        expected = clean[1:] + np.sign(t[1:]) * delta
    else:
        expected = clean[1:]
    assert np.max(np.abs(reports[1:] - expected)) < 2e-14
    # No further evaluations. Select the first lowest report, including origin.
    best = int(np.argmin(reports))
    origin = -float(.5 * (p @ p) + g(*p))
    gap = origin + clean[best]
    assert np.linalg.norm(p) <= 1 + 1e-14 and gap >= -1e-13
    assert gap <= origin + (2 * delta if law == 'sign' else 0.) + 1e-13
    return dict(case=case, law=law, draw=draw, gap=gap, origin=origin,
                status=result.status, calls=len(log)-1, spare=spare,
                qmax=radii.max(), norm=radii[best], best=best,
                report=reports[best], near=int(near))


def main():
    start = perf_counter()
    assert np.max(np.abs(PAIRS.transpose(0, 2, 1) @ PAIRS - np.eye(2))) < 1e-13
    assert np.array_equal(PAIRS, frames(16384)[:DRAWS])
    print('SciPy', scipy.__version__, 'NumPy', np.__version__,
          'frame digest', sha256(PAIRS.tobytes()).hexdigest(), flush=True)
    tasks = [(idx, law, draw) for idx in range(len(FAMILIES))
             for law in LAWS for draw in range(DRAWS)]
    with ProcessPoolExecutor(max_workers=3) as pool, Path('coby.csv').open('w', newline='') as out:
        rows = []
        for i, row in enumerate(pool.map(trial, tasks, chunksize=4)):
            if i == 0:
                writer = csv.DictWriter(out, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows) % DRAWS == 0:
                out.flush()
                cell = rows[-DRAWS:]
                gaps = np.array([r['gap'] for r in cell])
                diffs = gaps - row['origin']
                print(f"{perf_counter()-start:6.1f}s {row['case']:14} {row['law']:7} "
                      f"mean={gaps.mean():.10g} p95={np.quantile(gaps,.95):.10g} "
                      f"worst={gaps.max():.10g} regressions={sum(diffs>1e-13)}/{DRAWS} "
                      f"max_increase={diffs.max():.10g} spare={sum(r['spare'] for r in cell)}",
                      flush=True)
    assert len(rows) == len(set((r['case'], r['law'], r['draw']) for r in rows)) == len(tasks)
    print('verified rows', len(rows), 'paid', sum(r['calls'] for r in rows),
          'spare', sum(r['spare'] for r in rows), 'qmax', max(r['qmax'] for r in rows),
          'statuses', sorted({r['status'] for r in rows}), flush=True)


if __name__ == '__main__':
    main()
