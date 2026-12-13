"""Frozen comparison. Use an empty output directory with seed.txt and freeze.sha256."""
from pathlib import Path
import csv
from hashlib import sha256
import sys

import numpy as np
from numpy.linalg import norm
import scipy
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from probe import frame, probe, project
from recursive import recursive
from split import fixed

D, K, N, M = 128, 64, 32, 18
NOISE = 0., .02
SHAPES = 'Cycle', 'LogCosh', 'Near'
METHODS = 'Two', 'Default', 'Fixed', 'Center', 'COBYQA'
ZERO = np.zeros(D)
TOL = 1.e-12


class Columns:
    """Couple a block's Gaussian randomness by column index, preserving iid law."""
    def __init__(self, gaussian):
        self.g = gaussian
        self.n = 0

    def normal(self, size):
        d, b = size
        assert d == D and self.n+b <= K
        self.n += b
        return self.g[:, self.n-b:self.n].copy()


def instance(name, seed, i):
    rng = np.random.default_rng([seed, i, int(name != 'Cycle'), 0])
    sign = rng.choice([-1, 1])
    B = frame(D, D, rng)
    if name == 'Cycle':
        u = B @ ((np.sqrt(.9)*(-1.)**np.arange(D) + np.sqrt(.1))/np.sqrt(D))

        def F(x):
            z = x-u
            q = B.T @ z
            r = (q-np.roll(q, 1))/2
            return (z@z)/2 + 1.5*(r@r)
    else:
        C = frame(D, D, rng)
        u = rng.normal(size=D)
        u *= (.02 if name == 'Near' else 1.)/norm(u)
        t = 2*np.sqrt(D)

        def F(x):
            z = x-u
            v = sum(np.log(np.cosh(t*(Q.T@z))).sum() for Q in (B,C))
            return (z@z)/2 + 1.5*v/t**2

    assert abs(F(u)) <= TOL and norm(u) <= 1+TOL
    private = np.random.default_rng([seed, i, int(name != 'Cycle'), 1])
    return F, sign, private.normal(size=(D, K))


class Oracle:
    def __init__(self, F, sign, c):
        self.F = F
        self.delta = c/np.sqrt(D)
        self.origin = self.last = F(ZERO)
        self.offset = sign*self.delta
        self.maxnorm = 0.
        self.calls = 0

    def __call__(self, x):
        assert self.calls < K and norm(x) <= 1+TOL
        self.calls += 1
        self.maxnorm = max(self.maxnorm, norm(x))
        value = self.F(x)
        error = self.delta if value <= self.last else -self.delta
        self.last = value
        return value-self.origin+self.offset+error


def solve(method, F, sign, g, c):
    read = Oracle(F, sign, c)
    rng = Columns(g)
    status, spare = '', 0
    if method in METHODS[:2]:
        x = recursive(read, D, c, blocks=2 if method == 'Two' else None, rng=rng)
    elif method == 'Fixed':
        x = fixed(read, D, c, rng)
    elif method == 'Center':
        x = probe(read, D, c, method='center', rng=rng)
    else:
        Q = frame(D, K, rng)
        history = []

        def value(z):
            y = project(Q[:, :M]@z)
            if not history:
                assert norm(y) == 0.
                f = 0.
            else:
                f = read(y)
            history.append((f,y))
            return f

        res = minimize(value, np.zeros(M), method='COBYQA',
                       options={'maxfev': K+1, 'initial_tr_radius': .25})
        status = res.status
        assert len(history) == res.nfev == read.calls+1
        spare = K-read.calls
        for j in range(spare):
            y = .25*Q[:, M+j%(K-M)]
            history.append((read(y), y))
        x = min(history, key=lambda pair: pair[0])[1]

    assert rng.n == K and read.calls == K and norm(x) <= 1+TOL
    gap = F(x)
    assert -TOL <= gap <= 8+TOL
    return dict(method=method, gap=gap, origin=read.origin, calls=read.calls,
                max_query=read.maxnorm, output_norm=norm(x), status=status, spare=spare)


def save(file, rows):
    with (HERE/file).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def stats(x):
    return dict(mean=x.mean(), se=x.std(ddof=1)/np.sqrt(N),
                q95=np.quantile(x,.95), maximum=x.max())


def pair(tags, diff):
    return dict(**tags, **stats(diff), wins=int((diff < -TOL).sum()),
                losses=int((diff > TOL).sum()))


def main():
    assert __debug__ and scipy.__version__ == '1.16.3'
    for line in (HERE/'freeze.sha256').read_text().splitlines():
        h, path = line.split()
        assert sha256((HERE/path).read_bytes()).hexdigest() == h
    seed = int((HERE/'seed.txt').read_text())
    print('Seed', seed, 'numpy', np.__version__, 'scipy', scipy.__version__, flush=True)
    raw, means, contrasts, noisy = [], [], [], []
    for shape in SHAPES:
        data = {}
        for i in range(N):
            F, sign, g = instance(shape, seed, i)
            for c in NOISE:
                for m in METHODS:
                    row = solve(m, F, sign, g, c)
                    raw.append(dict(shape=shape, draw=i, c=c, offset_sign=sign, **row))
                    data.setdefault((c,m), []).append(row['gap'])
                    if m == METHODS[0]:
                        data.setdefault((c,'Origin'), []).append(row['origin'])

        data = {k: np.asarray(v) for k, v in data.items()}
        for c in NOISE:
            for m in METHODS:
                x, start = data[c,m], data[c,'Origin']
                means.append(dict(shape=shape, c=c, method=m, **stats(x),
                                  origin=start.mean(), worse=int((x-start>TOL).sum())))
            for m in METHODS[:2]:
                for other in METHODS[2:]:
                    tags = dict(shape=shape, c=c, method=m, minus=other)
                    contrasts.append(pair(tags, data[c,m]-data[c,other]))
        for m in METHODS:
            noisy.append(pair(dict(shape=shape, method=m), data[.02,m]-data[0.,m]))
        print(shape, N, 'draws completed', flush=True)

    save('outcomes.csv', raw)
    save('summary.csv', means)
    save('paired.csv', contrasts)
    save('noise.csv', noisy)
    print(len(raw), 'traces checked,', sum(r['calls'] for r in raw),
          'paid calls,', sum(r['spare'] for r in raw), 'spare', flush=True)


if __name__ == '__main__':
    main()
