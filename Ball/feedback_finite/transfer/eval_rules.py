"""Paired rules on low-rank fixtures. All coordinates below are public frame indices."""
from predict import *
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'simplex'))
from step import robust_step
from functools import lru_cache
names=['Full','Long','Match','Still','Frozen','Rev','Old','Four','ZeroGuard','Guard','OrthGuard']
laws=['exact','alternating','adverse']
def frame(d,q,rep):
    X=np.random.default_rng(442801+rep).normal(size=(d,q))
    U,R=np.linalg.qr(X,mode='reduced')
    return U*np.sign(np.diag(R))[None,:]
def sample(d,q,N,generator):
    X=generator.normal(size=(N,d,q))
    U,R=np.linalg.qr(X,mode='reduced')
    return U*np.sign(np.diagonal(R,axis1=-2,axis2=-1))[:,None,:]
def sq(X):return np.einsum('ij,ij->i',X,X)
def align(X,S):return np.einsum('ij,ijk->ik',X,S[:,:X.shape[1],:])
def clip(X):return X/np.maximum(1,np.sqrt(sq(X))/.99)[:,None]
@lru_cache(None)
def mat(b,ortho):
    if ortho:return 1.,1.,1.
    p=max(.1,1/b)
    a=np.sqrt(b*(1-p)/(b-1))
    z=np.sqrt(b*p)
    return a,z,1/a
def apply(V,a,z):
    return a*V+(z-a)*V.mean(axis=1,keepdims=True)
def trial(d,S,obj,law,near=False,export=False):
    N=len(S)
    m=d//4;k=2*m
    delta=(.02/np.sqrt(d) if law!='exact' else 0.)
    h=.1 if delta else 1.e-6
    y0=delta if law=='adverse' else 0.
    initial=-.5*obj.beta*(obj.star@obj.star)-obj.phi(obj.star)
    def probe(t,r2,idx):
        f=.5*obj.beta*r2+obj.phi(t)
        if law=='adverse':
            return f+y0-delta*np.sign(f-1.25*r2)
        return f+delta*(1-2*(idx%2))
    def pilot(b,ortho=False):
        a,z,K=mat(b,ortho or not delta)
        f=probe(h*apply(S[:,:b],a,z),h*h,np.arange(b))
        return -apply(f-1.25*h*h,1/a,1/z)/(4*h),f,K
    def fresh(X,b):
        n=X.shape[1]
        f=probe(align(X,S)[:,None,:]+h*S[:,n:n+b],sq(X)[:,None]+h*h,np.arange(n,n+b))
        return -(f-f.mean(axis=1,keepdims=True))/(4*h)
    def score(X):
        return .5*obj.beta*sq(X)+obj.phi(align(X,S))+initial
    def block(X,Z):return np.concatenate((X,Z),axis=1)
    def guard(orth=False):
        Y,y,K=pilot(m,orth)
        B=1.404-1.284*sq(Y)
        b=B[:,None]
        anchor=1.141*Y
        legal=sq(anchor)<=.99**2
        Z=np.where(legal[:,None],anchor,0.)
        U=fresh(Z,m)
        raw=block(b*Y,1.156*U)
        revised=np.where(legal[:,None],clip(raw),0.)
        E0=K*np.sqrt(m)/(4*h)*(.75*h*h+2*delta)
        E1=np.sqrt(m)/(4*h)*(.75*h*h+delta)
        ylen=np.sqrt(sq(Y));ulen=np.sqrt(sq(U))
        D=-2*B*(2-B)*sq(Y)+4*abs(B)*E0*ylen-2*1.156*(2-1.156)*sq(U)+4*1.156*(E1+.375*abs(B-1.141)*ylen)*ulen
        accept=legal&(sq(raw)<=.99**2)&(D<=0.)
        zero=np.where(accept[:,None],raw,0.)
        safe=zero.copy()
        a,z,_=mat(m,orth or not delta)
        A=h*(a*np.eye(m)+(z-a)/m)
        for ii in np.flatnonzero(~accept):
            # In these coordinates A is already upper-level. This call never reads obj or S.
            ans=robust_step(A,y[ii],delta,iterations=12 if d==128 else 0)
            safe[ii,:m]=ans.point
        return Y,b,legal,U,revised,zero,safe,accept
    Y,b,legal,U,rev,zero,safe,accepted=guard()
    full=pilot(k)[0]
    stat=fresh(Y*0.,m)
    old=clip(1.211199*Y)
    X=dict(Full=clip(1.2*full),Long=clip(1.4*full),
           Match=clip(1.2*block(Y,stat)),Still=clip(block(b*Y,1.156*stat)),
           Frozen=np.where(legal[:,None],clip(block(1.2*Y,1.156*U)),0.),
           Rev=rev,Old=clip(block(old,1.131483*fresh(old,m))),ZeroGuard=zero,Guard=safe)
    steps=(1.216644508995314,1.180690595648017,1.135376729080111,1.076975732541028)
    four=clip(steps[0]*pilot(d//8)[0])
    for v in steps[1:]:four=clip(block(four,v*fresh(four,d//8)))
    X['Four']=four
    orth=(near and d==128 and delta)
    X['OrthGuard']=guard(True)[6] if orth else safe
    if export:return X
    gaps=np.stack([score(X[meth]) for meth in names])
    assert np.isfinite(gaps).all() and gaps.min()>-1e-10
    for method in ('Guard','ZeroGuard','OrthGuard'):
        assert gaps[names.index(method)].max()<=initial+1e-10
    return np.vstack((gaps,accepted,(sq(safe)>0)&~accepted,b[:,0],np.full(N,initial)))
def summarize(d,rad,obj,l,dat):
    rows=[];pairs=[]
    base=dat[0]
    accept,rec,B,start=dat[-4:]
    m=len(base)
    for j,name in enumerate(names):
        if name=='OrthGuard' and (rad==1 or l=='exact'):continue
        gap=dat[j];v=gap-base
        rows.append(dict(d=d,radius=rad,name=obj.name,law=l,method=name,n=m,mean=gap.mean(),
             se=gap.std(ddof=1)/np.sqrt(m),origin=start.mean(),regress=(gap>start+1e-12).mean(),
             change=(gap-start).mean(),difference=v.mean(),pairedSE=v.std(ddof=1)/np.sqrt(m),
             loss=(v>1.e-12).mean(),tail=np.quantile(v,.95),worst=v.max(),
             proposal_accepted=accept.mean(),fallback_moved=rec.mean(),mean_step=B.mean()))
    for method,base in [('Rev','Frozen'),('Rev','Still'),('Rev','Match'),('Rev','Old'),('Rev','Long'),
                   ('Rev','Four'),('Guard','ZeroGuard'),('Guard','Rev')]:
        diff=dat[names.index(method)]-dat[names.index(base)]
        pairs.append(dict(d=d,radius=rad,name=obj.name,law=l,method=method,base=base,
             difference=diff.mean(),pairedSE=diff.std(ddof=1)/np.sqrt(m),loss=(diff>1e-12).mean(),
             tail=np.quantile(diff,.95),worst=diff.max()))
    return rows,pairs
def main():
    from withheld import families
    rng=np.random.default_rng(int(Path('seed.txt').read_text()))
    rows=[];pairs=[]
    for d in [128]+[d for d in dims if d!=128]:
        for rad in ([1.,.02] if d==128 else [1.]):
            N=256 if rad<1 else 1024 if d==128 else 512
            use=laws if d==128 else laws[:2]
            for obj in families(rad):
                path=Path(f'raw/{d}_{rad}_{obj.name}.npz')
                S=sample(d,obj.q,N,rng)
                if d==128:
                    for rep in range(12):S[rep]=frame(d,obj.q,rep)
                if path.exists():
                    D=np.load(path)['D']
                else:
                    D=np.stack([trial(d,S,obj,l,rad<1) for l in use])
                    np.savez_compressed(path,D=D,names=names,laws=use)
                for li,l in enumerate(use):
                    rs,ps=summarize(d,rad,obj,l,D[li])
                    rows+=rs;pairs+=ps
                table('cells.csv',rows);table('pairs.csv',pairs)
                print(d,rad,obj.name,flush=True)
if __name__=='__main__':main()
