"""A small rank-transfer test in the coordinates of the original function."""
from pathlib import Path
import csv, sys
import numpy as np

import tilt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import window, band

D = 128
N = 512
NAMES = ['Tilt', 'Primary', 'Sec30', 'Sec31', 'Window1', 'Simplex34', 'Fixed32']
CALLS = [64, 62, 62, 64, 64, 64, 64]
SHAPES = ['soft', 'broad', 'even']
LAWS = ['exact','alternating','midpoint','opposing']
GAPS = [.02592, 0.]
U = band.simplex(62)

def frame(seed):
    # Consume the exact d x 60 draw used by the callable solver, then append
    # one independent column for the 61-dimensional simplex control.
    rng = np.random.default_rng(int(seed))
    X = np.column_stack((rng.standard_normal((D,60)),rng.standard_normal(D)))
    Q,T = np.linalg.qr(X, mode='reduced')
    Q *= np.where(np.diag(T)<0,-1.,1.)
    return Q.T


def unit(w,fallback):
    norm = np.linalg.norm(w)
    return w/norm if norm else fallback


def run(seed, F, shape, law, gap, audit):
    g = np.sqrt(2*gap)
    delta = .02/np.sqrt(D) if law!='exact' else 0.
    h = tilt.radius(delta)
    def clean(x):
        s = np.sum(x[...,64:]**2,axis=-1)
        base = .5*np.sum(x*x,axis=-1)-g*x[...,0]
        if shape=='broad': return base+1.5*s
        if shape=='even': return base+3*s/(1+np.sqrt(1+16*s))
        return base
    def query(x, idx, late=False):
        y = clean(x)
        if law=='midpoint':
            return y-np.clip(y-1.25*np.sum(x*x,axis=-1),-delta,delta)
        if law=='opposing':
            return y+delta*(2*(idx%2)-1) if late else y
        return y+delta*(1-2*(idx%2))
    def late(w, old=False):
        vals = query(np.stack((-h*w,h*w)), np.arange(2), True)
        t,m,b = (window.step if old else tilt.check)(*vals,h,delta)
        assert clean(t*w)+b<1.e-12
        return t*w,m
    rays = F[:30]
    offsets = F[30:60]
    ym = query(-tilt.R*rays+tilt.A*offsets,0)
    yp = query(+tilt.R*rays+tilt.A*offsets,1)
    main,side = tilt.coefficients(ym,yp)
    z = main@rays
    x1,m1 = late(unit(z,F[0]))
    x2,m2 = late(unit(z+side@offsets,F[0]))
    win = bool(m2>m1)
    x = x2 if win else x1
    if audit:
        log = []
        def read(v):
            idx = len(log)
            assert np.linalg.norm(v)<=1.+1.e-12
            log.append(v)
            return query(v, idx, idx>=60)
        result = tilt.solve(read,c=.02 if delta else 0.,seed=int(seed))
        assert len(log)==result.calls==64
        assert abs(clean(result.x)-clean(x))<1.e-12, (result, x)
        assert np.linalg.norm(result.x)<=1. and clean(result.x)+result.guaranteed<1.e-12
    central = (query(-F[:32],0)-query(F[:32],1))/2
    def pair(n): return unit(central[:n]@F[:n],F[0])
    simplex = U.T@F
    yf = query(.34*simplex,np.arange(62))
    v = unit((-yf)@simplex,F[0])
    points = np.array([x,x1,late(pair(30))[0],late(pair(31))[0],late(pair(31),True)[0],
                       late(v)[0],central@F[:32]/4])
    assert np.linalg.norm(points,axis=-1).max()<=1.+1.e-12
    losses = clean(points)+gap
    assert losses.min()>-1.e-12 and losses[:-1].max()<=gap+1.e-12
    return losses, win, np.linalg.norm(points,axis=-1)


def main():
    seeds = np.random.default_rng(2026121330).integers(0,2**63-1,size=N)
    values = np.empty((len(GAPS),len(SHAPES),len(LAWS),N,len(NAMES)))
    wins = np.empty(values.shape[:-1],bool)
    lengths = np.empty_like(values)
    cells = list(np.ndindex(values.shape[:3]))
    for i,seed in enumerate(seeds):
        F = frame(seed)
        for s in cells:
            a,b,c = s
            values[s][i],wins[s][i],lengths[s][i] = run(
                seed,F,SHAPES[b],LAWS[c],GAPS[a],i==0)
    np.savez_compressed('raw.npz',seeds=seeds,values=values,lengths=lengths,wins=wins,
                        methods=NAMES,shapes=SHAPES,laws=LAWS,gaps=GAPS)
    with open('scores.csv','w',newline='') as buf:
        out = csv.writer(buf)
        out.writerow(['shape','gap','law','method','calls','N','mean','p95','max',
                      'minusTilt','pairedSE','better','worse','move','regress','augmented'])
        for s in cells:
            a,b,c=s
            for i,name in enumerate(NAMES):
                y = values[s][:,i]
                t = y-values[s][:,0]
                out.writerow([SHAPES[b],GAPS[a],LAWS[c],name,CALLS[i],N,y.mean(),
                            np.quantile(y,.95),y.max(),t.mean(),t.std(ddof=1)/np.sqrt(N),
                            np.sum(t<-1.e-13),np.sum(t>1.e-13),np.sum(lengths[s][:,i]>1.e-13),
                            np.sum(y>GAPS[a]+1.e-13),wins[s].sum() if i==0 else ''])
    print('completed',len(cells),'cells,',N,'common frames')

if __name__=='__main__':
    main()
