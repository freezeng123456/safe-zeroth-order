"""Retrospective replay of transfer/raw. No new orientations or tuning.

Run from stall via "$PY" asym_study/replay.py. All saved differences are
first method minus second method, in clean objective gap units.
"""
import csv
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
STALL = HERE.parent
SOURCE = STALL / 'transfer'
sys.path[:0] = [str(STALL), str(SOURCE)]
import asym, band, models
from models import D, dims, families, table

EPS = 1.e-12
NAMES = ['Asym4', 'Pair', 'Sym4', 'Asym255', 'Cal']
CONTRASTS = [('Asym4', name) for name in NAMES[1:]] + [
    ('Asym255','Pair'), ('Sym4','Pair'), ('Asym255','Cal')]
ALLOWED = ('exact', 'alternating', 'adverse', 'midpoint')
RAW = HERE / 'raw'


def stats(x):
    return dict(mean=x.mean(), se=x.std(ddof=1)/np.sqrt(len(x)),
                p95=np.quantile(x,.95), max=x.max())


def arrays(x):
    return np.asarray(x, dtype='float64')


def frame_trial(d, gap, obj, S, law):
    n = d//2 - 2
    delta = (0. if law=='exact' else .02/np.sqrt(d))
    shift = delta if law=='adverse' else 0.
    def f(w, r2):
        return .5*obj.beta*r2 + obj.phi(w)
    def report(w, r2, i):
        assert np.max(r2)<=1.
        clean = f(w, r2)
        rel = clean - 1.25*r2
        if law=='midpoint': y = clean - np.clip(rel,-delta,delta)
        elif law=='adverse': y = clean + shift - delta*np.sign(rel)
        else: y = clean + delta*(1 - 2*(i%2))
        assert np.max(abs(y - clean - shift))<=delta+EPS
        return y
    U = band.simplex(n)
    W = np.einsum('ij,bil->bjl', U, S[:,:n-1])
    y = report(asym.R*W, asym.R**2, np.arange(n))
    v, G = band.direction(y, U, asym.R)
    w = np.einsum('ij,ijk->ik', v, S[:,:n-1])
    assert np.max(abs(np.linalg.norm(v, axis=1)-1))<=EPS
    def ray(t): return w*np.asarray(t)[...,None]
    def val(t): return f(ray(t), t*t)
    def obs(t,i): return report(ray(t),t*t,i)
    def score(step, gain):
        change = val(step)
        assert np.min(gap+change)>=-EPS and np.max(abs(step))<=1.
        assert np.min(gain)>=-EPS and np.max(change+gain)<=EPS
        return gap+change, abs(step)
    # Independent Pair replay checks the exact calls and orientation.
    h = band.radius(delta)
    ym, yp = obs(-h,n), obs(h,n+1)
    t, m, lower = band.signed(ym,yp,h,delta)
    out = {'Pair':score(t,lower)}
    out['Sym4'] = score(*asym.move(m,np.sign(t)))
    a,b,z = asym.radii(y.mean(axis=1),delta)
    ya, yb = obs(-a,n), obs(b,n+1)
    ma, sign = asym.certificate(ya,yb,a,b,delta)
    out['Asym4'] = score(*asym.move(ma,sign))
    out['Asym255'] = score(*asym.move(ma,sign,2.55))
    if not delta:
        assert np.array_equal(out['Pair'][0],out['Asym255'][0])
        assert np.array_equal(out['Sym4'][0],out['Asym4'][0])
    # Separate one-sided certificate losses due to curvature and errors.
    q = -(w @ obj.grad(np.zeros(obj.q)))
    norm = np.linalg.norm(S[:,:n-1] @ obj.grad(np.zeros(obj.q)), axis=1)
    def diagnose(a,b,ya,yb):
        fa, fb = val(-a), val(b)
        lk = q - (fa - fb - 2*a*a + .5*b*b)/(a+b)
        le = (2*delta - (ya-fa) + (yb-fb))/(a+b)
        assert min(lk.min(), le.min())>=-1.e-9
        return lk, le
    sk, se = diagnose(h,h,ym,yp)
    ak, ae = diagnose(a,b,ya,yb)
    if delta:
        np.testing.assert_allclose(np.maximum(0.,q-ak-ae),ma,atol=EPS,rtol=0)
    diag = dict(z=z,a=a,b=b,norm=norm,q=q,pilot_norm=G,
                sym_curve_loss=sk,sym_error_loss=se,asym_curve_loss=ak,asym_error_loss=ae,
                sym_margin=m,asym_margin=ma,sym_reverse=t<0,asym_reverse=sign<0,
                sym_only=(m>0)&(ma==0),asym_only=(ma>0)&(m==0))
    return out,diag


def verify_solver():
    count = 0
    for d in (8, 17, 128):
        for c in (0.,1.e-10,.02,.25,4.):
            for lam in (1.,2.5,4.):
                for length in (0.,.02,1.):
                    for err in (-1,0,1):
                        delta = c/np.sqrt(d)
                        g = np.eye(d)[0]*lam*length
                        def f(x): return .5*lam*(x@x)-g@x
                        trace = []
                        def read(x):
                            assert np.linalg.norm(x)<=1.
                            trace.append(x)
                            return f(x)+err*delta*(1+(-1)**len(trace))
                        ref = asym.solve(read,d,c,seed=count)
                        assert ref.calls == len(trace) == d//2
                        assert np.linalg.norm(ref.x)<=1.
                        assert f(ref.x)+ref.guaranteed<=EPS
                        assert ref.guaranteed>=0.
                        if not length: assert not np.any(ref.x)
                        count += 1
    for idx in (0, 62, 63):
        def broken(x):
            nonlocal calls
            calls += 1
            return np.nan if calls-1==idx else 0.
        calls = 0
        try: asym.solve(broken,seed=1)
        except ValueError: pass
        else: raise AssertionError('invalid report accepted')
    print(count,'standalone solves incl. stationary, odd d and clipping, plus invalid-report tests passed.')


def diagnostic(d,g,obj,p):
    # Separate scalar diagnostic. Its stored exact pilot norm G equals
    # the projected gradient norm and slope q, so no new frames are drawn.
    t, saved, q = np.load(p)['P']
    L, delta = obj.beta,.02/np.sqrt(d)
    n=d//2
    h = band.radius(delta)
    def f(t): return .5*L*t*t-t*q
    step, ms, _ = band.signed(f(-h)-delta,f(h)+delta,h,delta)
    np.testing.assert_allclose(step,t,atol=EPS,rtol=0)
    np.testing.assert_allclose(-f(step),saved,atol=EPS,rtol=0)
    a,b,z=asym.radii(.5*L*asym.R**2,delta)
    m, signs=asym.certificate(f(-a)-delta,f(b)+delta,a,b,delta)
    observed=[]
    vals = {'Pair':(t,saved), 'Sym4':(ms/4,-f(ms/4)),
            'Asym4':(m/4,-f(m/4)), 'Asym255':(m/2.55,-f(m/2.55))}
    for name,(step,gain) in vals.items():
        assert gain.min()>=-EPS and np.max(abs(step))<=1.
        diff=vals['Pair'][1]-gain
        observed.append(dict(d=d,gap=g,shape=obj.name,method=name,N=len(gain),calls=n,
                     move=np.mean(step!=0),regress=np.mean(gain< -EPS),**stats(g-gain),
                     **{'minus_pair_'+k:v for k,v in stats(diff).items()}))
    return observed


def main():
    verify_solver()
    raw_hash={}
    def track(p):
        raw_hash[str(p.relative_to(STALL))]=sha256(p.read_bytes()).hexdigest()
        return p
    RAW.mkdir(exist_ok=True)
    records=[]; contrasts=[]; diagnosis=[]; checks=[]
    for d in dims:
        for g in ([D,D/4,4*D] if d==128 else [D]):
            for obj in families(g):
                path=track(SOURCE/'raw'/f'{d}_{g}_{obj.name}.npz')
                if obj.q==1: checks+=diagnostic(d,g,obj,track(path.with_name('check_'+path.name)))
                with np.load(path) as F:
                    S=F['S']; labels=list(F['names']); laws=list(F['laws'])
                    calls=F['calls']; frozen=F['gaps']; moves=F['moves']
                assert laws==[l for l in ALLOWED if d==128 or l!='adverse']
                assert calls[labels.index('Pair')]==calls[labels.index('Cal')]==d//2
                assert len(S)==(1024 if d==128 and g==D else 256)
                spool=[]
                for i, law in enumerate(laws):
                    tag=dict(d=d,gap=g,shape=obj.name,law=law,N=len(S))
                    out,diag=frame_trial(d,g,obj,S,law)
                    pi=labels.index('Pair')
                    ci=labels.index('Cal')
                    np.testing.assert_allclose(out['Pair'][0],frozen[i,pi],rtol=0,atol=EPS)
                    np.testing.assert_allclose(out['Pair'][1],moves[i,pi],rtol=0,atol=EPS)
                    out['Pair']=(frozen[i,pi],moves[i,pi])
                    out['Cal']=(frozen[i,ci],moves[i,ci])
                    for name in NAMES:
                        gap, step = out[name]
                        records.append(dict(**tag,method=name,calls=d//2,**stats(gap),
                            move=np.mean(step>EPS),regress=np.mean(gap>g+EPS),
                            worst_change=gap.max()-g))
                    for first,second in CONTRASTS:
                        diff=out[first][0]-out[second][0]
                        contrasts.append(dict(**tag,first=first,second=second,call_diff=0,
                                   **stats(diff),win=np.mean(diff< -EPS),loss=np.mean(diff>EPS)))
                    diagnosis.append(dict(**tag,**{k:np.mean(a) for k,a in diag.items()}))
                    spool.append(dict(gaps=np.stack([out[k][0] for k in NAMES]),
                                      moves=np.stack([out[k][1] for k in NAMES]),**diag))
                np.savez_compressed(RAW/path.name,names=NAMES,laws=laws,
                    **{k:np.stack([row[k] for row in spool]) for k in spool[0]})
    table(HERE/'scores.csv',records); table(HERE/'paired.csv',contrasts)
    table(HERE/'diagnostics.csv',diagnosis); table(HERE/'scalar.csv',checks)
    with open(HERE/'sources.sha256','w') as f:
        for name,digest in sorted(raw_hash.items()):
            print(digest,'',name,file=f)
    print('All Pair gap and movement replays agree to <=1e-12.')
    print(len(diagnosis),'cells;',sum(r['N'] for r in diagnosis),'paired draws;',len(checks)//4,'scalar checks.')
    print(sum(r['N']*r['calls'] for r in records)//len(NAMES),'paid evaluations per method, counting reused results.')
    print(sum(r['N']*r['regress'] for r in records),'regressions including controls.')
if __name__=='__main__':
    main()
