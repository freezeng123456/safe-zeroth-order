"""Ambient oracle replay of the 128-dimensional curvature experiment.

From repository root:
source work/env.sh
export PYTHONPATH="$PWD/work/scipy_pkg"
cd outputs/Ball/feedback_finite/price/line
"$PY" -B replay.py
"""
import csv
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import calibrate
import eval_line as low
import methods
from withheld_line import families

d, k = 128, 64
norm = np.linalg.norm
blocks = dict(Fixed30=(2,), Fixed35=(2,), Fixed40=(2,), Norm=(2,),
              Match=(0,), Raw=(0,1), Short=(0,1), Cal=(0,1), Plus=(2,3),
              Ray=(4,5,6), Rev=(7,8), Four=(9,10,11,12))
lengths = [63,1,64,1,62,1,1,32,32,16,16,16,16]
steps = (1.216644508995314,1.180690595648017,1.135376729080111,1.076975732541028)
worst = defaultdict(float)
runs, paid = Counter(), Counter()


def bound(label, x, tol):
    err = float(np.max(np.abs(x)))
    assert err <= tol, (label, err, tol)
    worst[label] = max(worst[label], err)


def orth(x):
    q,r = np.linalg.qr(x,mode='reduced')
    return q * np.where(np.diag(r)<0.,-1.,1.)


def complete(s, rep):
    # O.T @ [e_1,...,e_q] = s, with a fixed ambient objective.
    rest = np.random.default_rng(61428+rep).normal(size=(d,d-s.shape[1]))
    O = orth(np.column_stack((s,rest))).T
    bound('completion', O[:s.shape[1]].T-s, 2.e-14)
    bound('orthogonality', O.T@O-np.eye(d), 2.e-14)
    return O


class Paired(np.random.Generator):
    """Replay only. The existing algorithms apply QR to the given frame."""
    def __init__(self,O):
        super().__init__(np.random.PCG64(332))
        self.O, self.n = O, 0
    def normal(self, *, size):
        assert self.n==0 and size in ((d,k-1),(d,k-2))
        self.n += 1
        return self.O[:,:size[1]].copy()


def observe(S,obj,law):
    # Observe returns of the simulator's oracle. No edits to the simulator.
    trace = []
    def hook(frame,event,y):
        if (event=='return' and frame.f_code.co_name=='oracle' and
                frame.f_code.co_filename==low.trial.__code__.co_filename):
            env = frame.f_locals
            b = lengths[len(trace)]
            shape = len(S),b
            trace.append((env['w'].reshape(*shape,obj.q),
                          np.broadcast_to(env['r2'],y.shape).reshape(shape),
                          np.atleast_1d(env['idx']), y.reshape(shape)))
    prev = sys.getprofile()
    sys.setprofile(hook)
    try:
        X = low.trial(d,S,obj,law,export=True)
    finally:
        sys.setprofile(prev)
    assert len(trace)==len(lengths)
    return X,trace


def project(x,r=1.):
    return x/max(1.,norm(x)/r)


def ambient(name, read, O, c, seed):
    if name=='Cal':
        ans = calibrate.solve(read,d,c,seed=seed)
        assert ans.calls==k
        return ans.x
    if name=='Ray':
        return methods.radial(read,d,c,rng=seed)
    h = .1 if c else 1.e-6
    def pilot(b):
        V = O[:,:b]
        if c:
            # Direct positive square root of the correlation matrix.
            G = np.full((b,b),(.1*b-1.)/(b-1.))
            np.fill_diagonal(G,1.)
            w,Q = np.linalg.eigh(G)
            V = V@((Q*np.sqrt(w))@Q.T)
        A = h*V.T
        y = np.array([read(x) for x in A])
        return np.linalg.lstsq(A,1.25*h*h-y,rcond=None)[0]
    def move(z,i,b):
        V = O[:,i:i+b]
        y = np.array([read(z+h*v) for v in V.T])
        return V@((y.mean()-y)/(4*h))
    if name=='Rev':
        Y = pilot(32)/4
        z = 1.141*Y
        legal = norm(z)<=.99
        W = move(z if legal else np.zeros(d),32,32)
        return project((1.404-1.284*(Y@Y))*Y+1.156*W,.99) if legal else np.zeros(d)
    if name=='Four':
        z = project((steps[0]/4)*pilot(16),.99)
        for j,t in enumerate(steps[1:],1):
            z = project(z+t*move(z,16*j,16),.99)
        return z
    b = 63 if name in ('Match','Raw','Short') else 64
    Z = pilot(b)
    if name.startswith('Fixed'):
        return project((int(name[-2:])/100)*Z)
    if name=='Match':
        return project(.35*Z)
    g = norm(Z)
    p = Z/g if g else O[:,0]
    if name=='Norm':
        return np.sqrt(.5)*p
    r = min(g/2,1.)
    y = read(r*p)
    wish = min(1.,g/np.clip(2*(y+g*r)/r**2,1.,4.)) if r else 0.
    if name=='Raw':
        return wish*p
    if name=='Short':
        return min(wish,r)*p
    assert name=='Plus'
    # Compute directional slope uncertainty via a separate linear solve.
    w = np.linalg.lstsq(np.array(read.sites[:-1]).T/h,p,rcond=None)[0]
    delta = c/np.sqrt(d)
    E = (.75*h+delta/h)*sum(abs(w)) + delta/h*abs(sum(w))
    cap = calibrate.safe_radius(r,y,g,E,delta)
    return (wish if wish<=cap else .99*cap)*p


def check(obj,law,O,X,trace,i,ref,labels,ordinary_seed=None):
    # Objective and optimizer on the first q ambient coordinates.
    c = 0. if law=='exact' else .02
    delta = c/np.sqrt(d)
    origin = delta if law=='adverse' else 0.
    def clean(x):
        v = x[:obj.q]
        return .5*obj.beta*(x@x)+(obj._h(v)-obj._offset)-v@obj._tilt
    opt = np.pad(obj.star,(0,d-obj.q))
    assert clean(np.zeros(d))==0. and abs(0.-origin)<=delta
    bound('origin_gap', -clean(opt)-ref[-1], 3.e-15)
    for name in labels:
        sites,reports = [],[]
        def read(x):
            j = len(sites)
            assert x.shape==(d,) and j<k+(name=='Plus')
            bound('site_norm', norm(x), 1.+2.e-14)
            value = clean(x)
            if law=='adverse':
                error = -delta*np.sign(value-1.25*(x@x))
            else:
                error = delta*(-1.)**j
            y = float(origin+value+error)
            assert abs(y-(origin+value))<=delta+2.e-15
            sites.append(x.copy())
            reports.append(y)
            return y
        read.sites = sites
        seed = Paired(O) if ordinary_seed is None else ordinary_seed
        x = ambient(name, read, O, c, seed)
        if ordinary_seed is None:
            assert seed.n==int(name in ('Cal','Ray'))
        j = 0
        for p in blocks[name]:
            t,r2,index,y = trace[p]
            end = j+lengths[p]
            assert np.array_equal(index,np.arange(j,end))
            A = np.array(sites[j:end])
            bound('site_active',A[:,:obj.q]-t[i], 5.e-9)
            bound('site_norm2',np.sum(A*A,axis=1)-r2[i], 5.e-9)
            bound('reply',np.array(reports[j:end])-y[i], 5.e-9)
            j = end
        assert j==len(sites)==k+(name=='Plus')-(name=='Match')
        bound('output_norm',norm(x),(.99 if name in ('Rev','Four') else 1.)+2.e-14)
        expected = O[:,:X[name].shape[1]]@X[name][i]
        bound('output_l2',norm(x-expected), 1.e-8)
        if name in ('Cal','Plus','Ray'):
            assert clean(x)<=1.e-12
        gap = clean(x)-clean(opt)
        bound('gap',gap-ref[low.names.index(name)], 1.e-8)
        label = name if ordinary_seed is None else name+'_ordinary'
        runs[label] += 1
        paid[label] += len(sites)


def coby(hashes):
    with open('coby.csv') as f:
        records = list(csv.DictReader(f))
    with np.load('coby_trace.npz') as file:
        sites,outputs,values,reports = [file[key] for key in ('x','output','clean','reports')]
    seen = set()
    use = Counter()
    for i,row in enumerate(records):
        radius,shape,rep = float(row['radius']),row['shape'],int(row['rep'])
        key = radius,shape,rep
        rank,law,calls = int(row['rank']),row['law'],int(row['calls'])
        assert hashes[key]==row['frame_sha256'] and 0<calls<=64 and calls+int(row['unused'])==64
        seen.add((*key,law,rank))
        use[calls] += 1
        obj = next(o for o in families(radius) if o.name==shape)
        S = orth(np.random.default_rng(732981+rep).normal(size=(d,obj.q)))
        A = sites[i,:calls+1]
        assert np.isnan(sites[i,calls+1:]).all() and np.all(A[0]==0.) and np.all(A[:,rank:]==0.)
        r2 = (A*A).sum(axis=1)
        bound('coby_site_norm',np.sqrt(r2),1.+2.e-14)
        val = .5*obj.beta*r2 + obj.phi(A@S)
        delta = .02/np.sqrt(d) if law!='exact' else 0.
        noise = (delta*(1-np.sign(val-1.25*r2)) if law=='adverse'
                 else delta*(-1.)**(np.arange(calls+1)-1))
        noise[0] = 0.
        y = reports[i,:calls+1]
        bound('coby_clean',val-values[i,:calls+1],2.e-14)
        bound('coby_report',val+noise-y,2.e-14)
        x = project(A[np.argmin(y)],.99)
        bound('coby_output',x-outputs[i],2.e-14)
        gap = .5*obj.beta*(x@x-obj.star@obj.star)+obj.phi(x@S)-obj.phi(obj.star)
        bound('coby_gap',gap-float(row['gap']),2.e-14)
    assert len(seen)==len(records)==720
    print('COBYQA hashes and traces',len(seen),'counts by calls',dict(use))


def main():
    for manifest in ('design.sha256','panel.sha256','seed.sha256'):
        for row in Path(manifest).read_text().splitlines():
            h,path = row.split()
            assert sha256(Path(path).read_bytes()).hexdigest()==h
    assert low.names==list(blocks)
    rng = np.random.default_rng(int(Path('seed.txt').read_text()))
    hashes = {}
    archived = 0
    for radius,n in ((1.,1024),(.02,256)):
        ids = [*range(13),n//2,n-1]
        for obj in families(radius):
            # Reproduce the original PRNG stream in order, independently of low.sample.
            S = np.stack([orth(rng.normal(size=(d,obj.q))) for _ in range(n)])
            for i in range(12):
                S[i] = orth(np.random.default_rng(732981+i).normal(size=(d,obj.q)))
                hashes[radius,obj.name,i] = sha256(S[i].tobytes()).hexdigest()
            O = [complete(S[t],t) for t in ids]
            with np.load(f'raw/128_{radius}_{obj.name}.npz') as data:
                D = data['D']
                assert list(data['names'])==low.names and tuple(data['laws'])==low.laws
            for li,law in enumerate(low.laws):
                ref = D[li]
                bound('seed_archive',low.trial(d,S,obj,law)-ref,1.e-13)
                archived += n
                X,trace = observe(S[ids],obj,law)
                for i,t in enumerate(ids):
                    check(obj,law,O[i],X,trace,i,ref[:,t],low.names)
                # Separate live integer seeds. For each algorithm reconstruct the
                # exact frame generated by its own public API, with no injection.
                for name,b in (('Cal',63),('Ray',62)):
                    seed = 33671+obj.q
                    gen = np.random.default_rng(seed)
                    U = orth(np.column_stack((gen.normal(size=(d,b)),gen.normal(size=(d,d-b)))))
                    A = U[:obj.q].T[None]
                    X,trace = observe(A,obj,law)
                    check(obj,law,U,X,trace,0,low.trial(d,A,obj,law)[:,0],[name],
                          seed if name=='Cal' else np.random.default_rng(seed))
            print(f'{radius:g} {obj.name} all three laws, {n} tapes checked, {len(ids)} paired ambient replays per method per law')
    print('Seeded objective/law tapes',archived)
    coby(hashes)
    for label,count in runs.items():
        print(label,'runs',count,'calls each',paid[label]//count)
    print('Total runs',sum(runs.values()),'total paid',sum(paid.values()))
    print('Maxima')
    for label,x in sorted(worst.items()):
        print(label,format(x,'.17g'))
    assert archived==19200 and sum(runs.values())==5460
    print('PASS')

if __name__=='__main__':
    main()
