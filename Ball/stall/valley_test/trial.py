"""Held-out Haar rotations of the valley. See protocol.md before running."""
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/'transfer'),str(HERE.parent/'asym_study')]
from models import D, families, table
import asym, band, window, explain
obj=next(o for o in families(D) if o.name=='valley')
assert obj.q==2
B=obj.beta
E=np.array([1.,2.35])-B
g=-obj.grad(np.zeros(2))
W=.34
assert abs(B*.5*(obj.star@obj.star)+obj.phi(obj.star)+D)<1e-15
sizes={d:2048 if d<=256 else 1024 for d in (96,108,112,116,128,256,4096,8000,8348,8704,16384)}
methods=('Asym4','Sym4','Pair','Window')
def dot(a,b): return np.einsum('...i,...i->...',a,b)
def unit(x):
    norm=np.sqrt(dot(x,x))
    assert np.all(norm>0)
    return x/norm[...,None],norm

def sample(rng,N,d):
    # Two independent Gaussian columns and Gram-Schmidt, cost O(Nd).
    u=unit(rng.normal(size=(N,d)))[0]
    v=rng.normal(size=(N,d))
    v=unit(v-u*dot(u,v)[:,None])[0]
    assert np.max(abs(dot(u,v)))<1e-13
    return np.stack([u,v],-1)

def reflect(x,h):
    return x-(2*(x@h))[:,None]*h

def pilot(S,d,delta,pair):
    n=d//2-2
    assert n%2==0
    if pair:
        V=S[:,:n//2]
        # Each pilot consumes one +delta reading at -W and one -delta at W.
        ym,yp=[.5*B*W**2+obj.phi(t*W*V)-t*delta for t in (-1.,1.)]
        z=(ym-yp)/(2*W)
        proxy=np.full(len(S),np.nan)
    else:
        V=S[:,:n-1]
        R=asym.R
        h=np.ones(n)/np.sqrt(n)
        h[-1]-=1
        h/=np.linalg.norm(h)
        scale=np.sqrt(n/(n-1))
        # U = scale [I_{n-1} 0] (I-2 h h^T). Apply U^T to active coordinates.
        Uv=np.pad(V,((0,0),(0,1),(0,0)))
        Uv-=2*h[None,:,None]*np.einsum('j,bji->bi',h,Uv)[:,None,:]
        y=.5*B*R**2+obj.phi(R*scale*Uv)+delta*(1-2*(np.arange(n)%2))
        proxy=y.mean(axis=1)
        z=-reflect(y-proxy[:,None],h)[:,:-1]/(scale*R)
    direction,norm=unit(z)
    v=np.einsum('bj,bji->bi',direction,V)
    return direction,norm,v,proxy

def run(S,d,c,dense=False):
    delta=c/np.sqrt(d)
    h=band.radius(delta)
    assert h==window.probe_radius(delta) and h<=W
    out={}
    for pair in (False,True):
        u,norm,v,proxy=pilot(S,d,delta,pair)
        q=v@g
        lam=B+(v*v)@E
        def report(r,e):return .5*B*r*r+obj.phi(np.asarray(r)[...,None]*v)+e
        for name in (('Window',) if pair else methods[:-1]):
            if name=='Asym4':
                a,b,z=asym.radii(proxy,delta)
            else:
                a=b=np.full(len(v),h)
                z=2*proxy/asym.R**2
            assert max(np.max(a),np.max(b))<=1
            ym,yp=report(-a,delta),report(b,-delta)
            K=((4-lam)*a*a+(lam-1)*b*b)/(2*(a+b))
            raw=q-K
            np.testing.assert_allclose(raw,(ym-yp-2*delta-2*a*a+.5*b*b)/(a+b),atol=2.e-15,rtol=1.e-13)
            if name=='Asym4':
                m,sign=asym.certificate(ym,yp,a,b,delta)
                t,cert=asym.move(m,sign)
            elif name=='Window':
                t,m,cert=window.step(ym,yp,h,delta)
            else:
                t,m,cert=band.signed(ym,yp,h,delta)
                if name=='Sym4':
                    t,cert=asym.move(m,np.sign(t))
            gap=D+report(t,0.)
            np.testing.assert_allclose(gap,D-t*q+.5*t*t*lam,atol=1.e-15,rtol=1.e-14)
            assert np.all((gap>=-1.e-12)&(gap<=D-cert+1.e-12))
            assert np.all(abs(t)<=1.)
            if dense:
                out[name]=(t[:,None]*u,m,cert,gap)
            else:
                out[name]=dict(gap=gap,t=t,q=q,ray=lam,K=K,margin=raw,
                    norm=norm,proxy=z,cert=cert,m=m)
    return out

def validate():
    # d-by-r thin QR for validation only, using the identical private seed and fixed active axes.
    d=128
    errs=[]
    for seed in range(3427934,3427950):
        for c in (.02,0.):
            for method,solve in [('Pair',band.solve),('Asym4',asym.solve),('Window',window.solve)]:
                r=(d//2-2)//2 if method=='Window' else d//2-3
                V,H=np.linalg.qr(np.random.default_rng(seed).standard_normal((d,r)),mode='reduced')
                V*=np.where(np.diag(H)<0,-1.,1.)
                S=V[:2].T[None,:,:]
                # Window's shorter pilot needs only its own leading rows.
                if method=='Window':
                    # Fill the unused simplex rows by a thin completion of the two columns.
                    residual=np.eye(2)-S[0].T@S[0]
                    S=np.pad(S,((0,0),(0,d//2-3-r),(0,0)))
                    S[0,r:r+2]=np.linalg.cholesky(residual).T
                results=run(S,d,c,True)
                paid=[]
                def clean(x):
                    return B*.5*(x@x)+obj.phi(x[:2])
                def read(x):
                    assert x@x<=1+1.e-12
                    paid.append(x)
                    return clean(x)+c/np.sqrt(d)*(1 if len(paid)%2 else -1)
                ref=solve(read,d,c,seed=seed)
                assert ref.calls==len(paid)==d//2
                for name in (('Pair','Sym4') if method=='Pair' else (method,)):
                    x=ref.x if name!='Sym4' else ref.x*(2.55/4)
                    cert=ref.guaranteed if name!='Sym4' else ref.margin**2/8
                    u,m,b,gap=results[name]
                    errs.append([np.linalg.norm(V@u[0]-x),abs(ref.margin-m[0]),
                                abs(b[0]-cert),abs(gap[0]-(D+clean(x)))])
    maxerr=np.max(errs,axis=0)
    print('Reference comparisons',len(errs),'max discrepancy x, m, guarantee, gap',maxerr,flush=True)
    assert np.max(maxerr)<1.e-12

def prediction(d,c,name):
    paired=name=='Window'
    R=W if paired else asym.R
    r=(d//2-2)//2 if paired else d//2-3
    p=r/d
    var=0. if paired else .5*R*R*(r-1)*(E@E-E.sum()**2/d)/((d-1)*(d+2))
    s2=p*(g@g+(c/R)**2)+var
    q=p*(g@g)/np.sqrt(s2)
    ray=B+p**2*((g*g)@E)/s2
    delta=c/np.sqrt(d)
    if name=='Asym4':
        a,b,_=asym.radii(.5*R*R*(B+E.sum()/d),delta)
        K=((4-ray)*a*a+(ray-1)*b*b)/(2*(a+b))
    else: K=.75*band.radius(delta)
    if not paired and c:
        prev=explain.predict(d)
        assert abs(q-prev['q'])<1.e-15 and abs(K-prev['asym_loss' if name=='Asym4' else 'sym_loss'])<1.e-15
    return q,ray,K

def stats(x):
    return dict(mean=x.mean(),se=x.std(ddof=1)/np.sqrt(len(x)),p95=np.quantile(x,.95),worst=x.max())
def summary(d,c,N,raw,scores,pairs):
    law='alternating' if c else 'exact'
    dat={name:{key:raw[f'{law}_{name}_{key}'] for key in
        ['gap','t','q','ray','norm','K','margin','m']} for name in methods}
    def conditional(x,sel):return x[sel].mean() if sel.any() else np.nan
    for name,x in dat.items():
        q,lam,K=prediction(d,c,name)
        moved=abs(x['t'])>1e-12
        row=dict(d=d,n=N,law=law,method=name,calls=d//2,q_pred=q,ray_pred=lam,K_pred=K,
            margin_pred=q-K,q=x['q'].mean(),ray=x['ray'].mean(),K=x['K'].mean(),
            margin=x['margin'].mean(),margin_se=x['margin'].std(ddof=1)/np.sqrt(N),
            margin_sd=x['margin'].std(ddof=1),move=moved.mean(),
            step=abs(x['t']).mean(),q_move=conditional(x['q'],moved),q_stop=conditional(x['q'],~moved),
            slope_margin_corr=np.corrcoef(x['q'],x['margin'])[0,1],
            ray_margin_corr=np.corrcoef(x['ray'],x['margin'])[0,1],
            regress=(x['gap']>D+1e-12).mean(),**stats(x['gap']))
        scores.append(row)
    for a,b in combinations(methods,2):
        diff=dat[a]['gap']-dat[b]['gap']
        pairs.append(dict(d=d,n=N,law=law,first=a,second=b,**stats(diff),
            adverse=(diff>1e-12).mean(),favorable=(diff< -1e-12).mean()))
def main():
    validate()
    (HERE/'raw').mkdir(exist_ok=True)
    scores,pairs=[],[]
    for d,N in sizes.items():
        cases=[]
        rng=np.random.default_rng(np.random.SeedSequence([819041407,d]))
        for i in range(0,N,32):
            S=sample(rng,32,d)
            cases.append({f'{law}_{name}_{key}':x for law,c in [('alternating',.02),('exact',0.)]
                for name,arr in run(S,d,c).items() for key,x in arr.items()})
        raw={key:np.concatenate([b[key] for b in cases]) for key in cases[0]}
        np.savez_compressed(HERE/'raw'/f'{d}.npz',**raw)
        for c in (.02,0.):summary(d,c,N,raw,scores,pairs)
        print('done',d,N,flush=True)
    table(HERE/'scores.csv',scores)
    table(HERE/'paired.csv',pairs)
if __name__=='__main__':main()
