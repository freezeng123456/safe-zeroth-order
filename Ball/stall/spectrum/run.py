"""Rotated frame comparison. Directory layout and protocol in protocol.md."""
from panel import *
import sys
from hashlib import sha256
from scipy.special import betaincc
from time import perf_counter
HERE=Path(__file__).resolve().parent
STALL=HERE.parent
sys.path[:0]=[str(STALL),str(STALL/'transfer'),str(STALL.parent/'feedback_finite'/'price'/'line')]
import band,asym,window,prior_panel as old
from prior_panel import align,sq

def normalize(z):
    norm=np.linalg.norm(z,axis=-1)
    v=z/np.where(norm==0,1.,norm)[:,None]
    v[norm==0,0]=1.
    return v,norm

def run(d,gap,S,obj,law):
    N=len(S);k=d//2;n=(k-2)//2
    delta=.02/np.sqrt(d) if law!='exact' else 0.
    h=window.probe_radius(delta)
    def clean(w,r2):return .5*obj.beta*r2+obj.phi(w)
    assert abs(gap+clean(obj.star,obj.star@obj.star))<2.e-13 and np.linalg.norm(obj.star)<=1.
    assert abs(clean(np.zeros(obj.q),0.))<1.e-15
    def query(w,r2,idx):
        assert np.max(r2)<=1.+1.e-12
        y=clean(w,r2)
        if law=='midpoint':return y-np.clip(y-1.25*r2,-delta,delta)
        if law=='adverse':return y+delta-delta*np.sign(y-1.25*r2)
        return y+delta*(1-2*(idx%2))
    def obs(v,t,idx):return query(align(v,S)*np.asarray(t)[...,None],t*t,idx)
    X=old.trial(d,S,obj,law,export=True)
    X={name:X[name] for name in ['Cal','Ray','Fixed35','Rev','Four']}
    y=query(h*S[:,:k],h*h,np.arange(k))
    s=(1.25*h*h-y)/h
    X['Gate']=.25*np.sign(s)*np.maximum(0.,abs(s)-(.75*h+2*delta/h))
    def simplex(j,R):
        U=band.simplex(j)
        w=U.T@S[:,:j-1]
        y=query(R*w,R*R,np.arange(j))
        return band.direction(y,U,R)[0],np.mean(y,axis=1)
    def paired(j,R):
        w=R*S[:,:j]
        ym=query(-w,R*R,2*np.arange(j))
        yp=query(w,R*R,2*np.arange(j)+1)
        return normalize((ym-yp)/(2*R))
    def verify(v,j):
        return obs(v,-h,j),obs(v,h,j+1)
    def assign(name,v,t):
        X[name]=v*np.asarray(t)[:,None]
    v,z=simplex(k-2,.63)
    ym,yp=verify(v,k-2)
    assign('Pair',v,band.signed(ym,yp,h,delta)[0])
    a,b,_=asym.radii(z,delta)
    am,sign=asym.certificate(obs(v,-a,k-2),obs(v,b,k-1),a,b,delta)
    assign('Asym4',v,asym.move(am,sign)[0])
    quality=[]
    grad=-obj.grad(np.zeros((1,obj.q)))[0]
    def control(name,v,j):
        ym,yp=verify(v,j)
        t,m,b=window.step(ym,yp,h,delta)
        assign(name,v,t)
        q=align(v,S)@grad
        quality.extend([q,m,b])
        return m
    v,g=paired(n,.34)
    m=control('Window34',v,2*n)
    assign('Cap',v,np.minimum(.5*m,np.sqrt(6*delta)/4))
    assign('Quarter',v,m/4)
    assign('Raw34',v,np.minimum(1.,g/4))
    u,_=paired(n,1.)
    control('Window1',u,2*n)
    v,g=paired(n+1,.34)
    control('Extra',v,2*n+2)
    assign('FixedPair',v,np.minimum(1.,g/4))
    control('Simplex34',simplex(k-2,.34)[0],k-2)
    control('Rank',simplex(n+1,.34)[0],n+1)
    names=list(X)
    calls=[{'Extra':k+2,'Rank':n+3,'Raw34':k-2}.get(nm,k) for nm in names]
    assert len(names)==17 and 2*n+2==k
    V=np.stack([gap+clean(align(x,S),sq(x)) for x in X.values()])
    M=np.stack([np.sqrt(sq(x)) for x in X.values()])
    assert np.min(V)>-1.e-12 and np.max(M)<=1.+1.e-12
    for name in set(names)-{'Fixed35','Raw34','FixedPair','Rev','Four'}:
        assert np.max(V[names.index(name)]-gap)<1.e-12,name
    for i,j in enumerate(['Window34','Window1','Extra','Simplex34','Rank']):
        assert np.max(V[names.index(j)]-gap+quality[3*i+2])<1.e-12
    return names,calls,V,M,np.stack(quality)

def diagnostic(d,S,obj,gap):
    n=(d//2-2)//2;delta=.02/np.sqrt(d);h=window.probe_radius(delta)
    w=S[:,:n]
    v,_=normalize((obj.phi(-w)-obj.phi(w))/2)
    s=align(v,S)
    def f(t):return .5*obj.beta*t*t+obj.phi(np.asarray(t)[...,None]*s)
    t,m,_=window.step(f(-h)-delta,f(h)+delta,h,delta)
    cutoff=3*delta/(obj.lam*gap)
    ok=sq(w[:,:,0])>cutoff
    assert np.array_equal(ok,t>0)
    pred=betaincc(n/2,(d-n)/2,min(1.,cutoff))
    return np.stack((t,m,-f(t))),dict(d=d,gap=gap,name=obj.name,N=len(S),cutoff=cutoff,forecast=pred,
                                        movement=ok.mean(),count=ok.sum(),gain=-f(t).mean())
def main():
    root=Path('raw');root.mkdir(exist_ok=False)
    checks=[]
    start=perf_counter()
    for d,gap,N,laws in configs():
        for obj in families(d,gap):
            S=frame(d,obj.q,N)
            path=root/f'{d}_{gap}_{obj.name}.npz'
            assert not path.exists()
            digest=[sha256(s.tobytes()).hexdigest() for s in S]
            out=[run(d,gap,S,obj,law) for law in laws]
            names,calls=out[0][:2]
            assert all(o[:2]==(names,calls) for o in out)
            V,M,diag=[np.stack(x) for x in zip(*(o[2:] for o in out))]
            if hasattr(obj,'lam'):
                check,s=diagnostic(d,S,obj,gap)
                checks.append(s)
            else:check=np.array([])
            np.savez_compressed(path,laws=laws,names=names,calls=calls,gaps=V,moves=M,diag=diag,check=check,frames=digest)
            print('%.1f'%(perf_counter()-start),path,flush=True)
    table('diagnostics.csv',checks)
if __name__=='__main__':main()
