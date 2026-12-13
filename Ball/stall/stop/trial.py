"""Precommitted stopping-time transfer. One physical frame per draw shared across all methods."""
from forecast import *
import run as prior
from prior_panel import sample,sq,align
import tilt
from time import perf_counter
from hashlib import sha256

def trial(d,gap,S,obj,law):
    N=len(S);k=d//2;n=(k-2)//2
    assert k==2*n+2
    c=.02 if law!='exact' else 0.
    delta=c/np.sqrt(d)
    h=tilt.radius(delta)
    def clean(w,r2):return .5*obj.beta*r2+obj.phi(w)
    def obs(w,r2,i):
        assert np.max(r2)<=1.+2.e-12
        y=clean(w,r2)
        if law=='midpoint':return y-np.clip(y-1.25*r2,-delta,delta)
        if law=='adverse':return y+delta-delta*np.sign(y-1.25*r2)
        return y+delta*(1-2*(i%2))
    def probes(v,r,j,V=S):
        z=align(v,V)
        return obs(-r*z,r*r,j),obs(r*z,r*r,j+1)
    def slope(z,R):
        i=2*np.arange(z.shape[1])
        return (obs(-R*z,R*R,i)-obs(R*z,R*R,i+1))/(2*R)
    X={};T={}
    def assign(name,v,t,gain):
        X[name]=v*t[:,None];T[name]=gain
    for R,L,label in [(1.,0.,'1'),(.28,.25,'28')]:
        _,_,B,b,E=renew.constants(d,c,R,L)
        s=slope(S[:,:n],R)
        # These are coupled hypothetical prefix replies: chosen checkpoints
        # inspect only the appropriate prefixes and reported values.
        final=prior.normalize(s)[0]
        ym,yp=probes(final,h,k-2)
        t,m,gain=renew.step(ym,yp,h,delta,b)
        assign('Continue'+label,final,t,gain)
        if label=='1':
            t,m,gain=tilt.check(ym,yp,h,delta)
            assign('Sec31',final,t,gain)
        stop=np.full(N,n)
        rank=np.full(N,n)
        for j in renew.checkpoints(n):
            first=np.linalg.norm(s[:,:j],axis=1)>=1.16*B+np.sqrt(j+1)*E
            stop[(stop==n)&first]=j
        primary=np.zeros((N,k))
        primary[:,:n]=s
        raw=primary.copy()
        for j in renew.checkpoints(n):
            ix=stop==j
            if not np.any(ix):continue
            num=2*(n-j)-2
            U=renew.simplex(num)
            rank[ix]=j+num-1
            block=S[ix,j:j+num-1]
            r=.18
            y=obs(r*(U.T@block),r*r,2*j+np.arange(num))
            u=renew.propose(y,U,r)
            z=align(u,block)
            G=(obs(-R*z,R*R,k-4)-obs(R*z,R*R,k-3))/(2*R)
            primary[ix,j:]=0.;raw[ix,j:]=0.
            primary[ix,j:j+num-1]=G[:,None]*u
            raw[ix,j:j+num-1]=-(num-1)/num*(y-y.mean(axis=1,keepdims=True))@U.T/r
        def emit(name,v,j):
            u=prior.normalize(v)[0]
            ym,yp=probes(u,h,j)
            t,m,gain=renew.step(ym,yp,h,delta,b)
            assign(name,u,t,gain)
        emit('Renew'+label,primary,k-2)
        if label=='1':
            emit('Blind',raw,k-2)
            emit('SaveTwo',raw,np.where(stop<n,k-4,k-2))
            assert np.allclose(X['Blind'],X['SaveTwo'],atol=1.e-13,rtol=0)
            diag=[stop,rank]
        else:diag.extend([stop,rank])
    # Tilt uses first n−1 axes as primary, next n−1 as secondary.
    j=n-1;U=S[:,:j];V=S[:,j:2*j]
    r2=tilt.R**2+tilt.A**2
    i=2*np.arange(j)
    a,b=tilt.coefficients(obs(-tilt.R*U+tilt.A*V,r2,i),obs(tilt.R*U+tilt.A*V,r2,i+1))
    v=prior.normalize(np.hstack((a,np.zeros_like(a))))[0]
    u=prior.normalize(np.hstack((a,b)))[0]
    t0,m0,b0=tilt.check(*probes(v,h,k-4),h,delta)
    t1,m1,b1=tilt.check(*probes(u,h,k-2),h,delta)
    sel=m1>m0
    assign('Tilt',np.where(sel[:,None],u,v),np.where(sel,t1,t0),np.where(sel,b1,b0))
    names=list(X)
    G=np.stack([gap+clean(align(x,S),sq(x)) for x in X.values()])
    M=np.stack([np.sqrt(sq(x)) for x in X.values()])
    assert np.max(M)<=1.+1.e-12
    assert np.min(G)>-1.e-12 and np.max(G-gap+np.stack(list(T.values())))<1.e-12
    C=np.full_like(G,k,dtype=int)
    C[names.index('SaveTwo')]-=2*(diag[0]<n)
    other,oc,og,om,_=prior.run(d,gap,S,obj,law)
    for name in ['Window1','Window34','Simplex34','Pair','Ray','Cal','Fixed35','FixedPair','Rev','Four']:
        names.append(name)
        G=np.vstack((G,og[other.index(name)]))
        M=np.vstack((M,om[other.index(name)]))
        C=np.vstack((C,np.full(N,oc[other.index(name)])))
    return names,C,G,M,np.stack(diag)
def main():
    rng=np.random.default_rng(int(Path('seed.txt').read_text()))
    dest=Path('raw');dest.mkdir(exist_ok=False)
    start=perf_counter()
    for d,gap,N,laws in configs():
        for obj in tasks(d,gap):
            path=dest/f'{d}_{gap}_{obj.name}.npz'
            S=sample(d,obj.q,N,rng)
            digest=sha256(S.tobytes()).hexdigest()
            panels=[trial(d,gap,S,obj,law) for law in laws]
            names=panels[0][0]
            assert all(a[0]==names for a in panels)
            C,G,M,H=[np.stack(a) for a in zip(*(r[1:] for r in panels))]
            np.savez_compressed(path,laws=laws,names=names,calls=C,gaps=G,moves=M,diag=H,frame=digest)
            print('%.1fs'%(perf_counter()-start),path,flush=True)
if __name__=='__main__':main()
