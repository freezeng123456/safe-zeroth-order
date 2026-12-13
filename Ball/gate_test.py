"""Run mathematical checks by default.

With --transfer, also perform the single retrospective comparison against
the frozen transfer draws. This writes gate.log exclusively and never
executes the older methods or changes any files in transfer/.
"""
import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from numpy.linalg import norm

from gate import gate
from probe import frame


def checks():
    rng = np.random.default_rng(147432)
    count = 0
    for d, k, c in [(2, 1, 0.), (7, 3, .02), (8, 4, 2.), (9, 9, .001)]:
        delta = c/np.sqrt(d)
        h = min(1., np.sqrt(8*delta/3)) if c else 1.e-6
        E = .75*h + 2*delta/h
        s = k/d
        beta = 1 + 3*s/(4 + np.sqrt(16-12*s+9*s*s))
        for radius in (0., 1.):
            u = radius*frame(d, 1, rng)[:, 0]
            # A nonquadratic C^1 objective with curvature in [1,4].
            def F(x):
                z = x-u
                p = z.clip(min=0.)
                return .5*(z@z) + 1.5*(p@p)

            start = F(np.zeros(d))
            for offset in (-delta, delta):
                for polarity in (-1, 1):
                    queries, reports = [], []

                    def read(x):
                        value = F(x)-start
                        err = polarity*delta*(1 if value <= 0 else -1)
                        queries.append(x.copy())
                        reports.append(value + offset + err)
                        return reports[-1]

                    z = gate(read, d, c, rng, k)
                    assert len(queries) == k and norm(z) <= 1+1.e-12
                    Q = np.stack(queries, axis=1)/h
                    np.testing.assert_allclose(Q.T@Q, np.eye(k), atol=1.e-12)
                    # Obtain w independently by projecting zero onto the
                    # derivative intervals from the two curvature bounds.
                    slope = np.asarray(reports)/h
                    w = np.clip(0., slope-2*h-2*delta/h, slope-.5*h+2*delta/h)
                    a = Q.T@(-u+3*np.maximum(-u, 0.))
                    tol = 2.e-9 if c == 0 else 1.e-12
                    assert np.all(w*a >= w*w-tol)
                    assert np.all(abs(w-a) <= 2*E+tol)
                    expected = -beta*(Q@w)/4
                    np.testing.assert_allclose(z, expected/max(1., norm(expected)),
                                               atol=1.e-13, rtol=1.e-13)
                    assert F(z) <= start - (4/beta-2)*(z@z) + tol
                    if radius == 0:
                        assert norm(z) <= tol
                    count += 1

    # Force active radial projection on a curvature-four quadratic.
    class Axis:
        def normal(self, size):
            return np.eye(*size)

    def read(x):
        return 2*(x@x)-4*x[0]

    np.testing.assert_array_equal(gate(read, 2, 0., Axis()), [1., 0.])
    print(count, "interval and descent checks passed, plus active projection")


def diagnostic():
    here = Path(__file__).resolve().parent
    folder = here/'transfer'
    path = here/'gate.log'
    if path.exists():
        raise FileExistsError(path)
    for line in (folder/'freeze.sha256').read_text().splitlines():
        digest, file = line.split()
        assert sha256((folder/file).read_bytes()).hexdigest() == digest
    seed = int((folder/'seed.txt').read_text())
    assert seed == 301927016232818090216046434877654401204
    file = folder/'outcomes.csv'
    assert sha256(file.read_bytes()).hexdigest() == (
        'e304aa5d32a5265a3dfbdb80f7b0ee470ebaf383d1a744f1c92e413a0c00832c')
    from transfer import run as t
    assert np.__version__ == '2.3.5' and t.scipy.__version__ == '1.16.3'
    with file.open() as f:
        prior = {(r['shape'], int(r['draw']), float(r['c']), r['method']): r
                 for r in csv.DictReader(f)}

    rows = []
    summary = [f'Retrospective Gate only, seed {seed}, d={t.D}, k={t.K}, n={t.N}',
               'shape c comparator mean se q95 max wins ties losses (Gate minus comparator)']
    for name in t.SHAPES:
        for c in t.NOISE:
            cell = []
            for i in range(t.N):
                F, sign, g = t.instance(name, seed, i)
                read, rng = t.Oracle(F, sign, c), t.Columns(g)
                z = gate(read, t.D, c, rng)
                gap = F(z)
                assert read.calls == rng.n == t.K and norm(z) <= 1+t.TOL
                assert -t.TOL <= gap <= read.origin - (4/1.2-2)*(z@z) + t.TOL
                row = dict(shape=name, draw=i, c=c, offset_sign=sign,
                           gap=gap, origin=read.origin, calls=read.calls,
                           max_query=read.maxnorm, output_norm=norm(z))
                for m in ('Fixed', 'COBYQA'):
                    old = prior[name, i, c, m]
                    assert int(old['calls']) == t.K and int(old['offset_sign']) == sign
                    assert abs(float(old['origin'])-read.origin) <= t.TOL
                    row[m] = float(old['gap'])
                rows.append(row)
                cell.append(row)
            x = np.array([r['gap'] for r in cell])
            stats = t.stats(x)
            summary.append(f'{name} {c:g} absolute ' +
                           ' '.join(f'{v:.9g}' for v in stats.values()))
            for other in ('origin', 'Fixed', 'COBYQA'):
                pair = t.pair({}, x-np.array([r[other] for r in cell]))
                wins, losses = pair.pop('wins'), pair.pop('losses')
                summary.append(f'{name} {c:g} {other} ' +
                               ' '.join(f'{v:.9g}' for v in pair.values()) +
                               f' {wins} {t.N-wins-losses} {losses}')
    summary.append(f"{len(rows)} traces, {sum(r['calls'] for r in rows)} paid calls")
    with path.open('x', newline='') as f:
        f.write('\n'.join(summary)+'\n\n')
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('\n'.join(summary))


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in ([], ['--transfer']):
        raise SystemExit("Run python gate_test.py [--transfer] without -O")
    checks()
    if sys.argv[1:]:
        diagnostic()
