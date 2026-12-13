"""Paired fixed, adaptive and rank controls. Protocol in protocol.md."""
import sys
from models import *
import coby
import withheld  # local fixture before previous study modifies the search path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import band,solver
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'feedback_finite'/'price'/'line'))
import prior_panel as prior
from prior_panel import align,sq,sample
unit=64*np.finfo(float).eps

def configs():
    for d in dims:
        for gap in ([D,D/4,4*D] if d==128 else [D]):
            main=d==128 and gap==D
            yield d,gap,1024 if main else 256,coby.LAWS if d==128 else tuple(l for l in coby.LAWS if l!='adverse')
def trial(d,gap,S,obj,law,rng):
    N=len(S); k=d//2
    c=0. if law=='exact' else .02
    delta=c/np.sqrt(d)
    def clean(w,r2):return .5*obj.beta*r2+obj.phi(w)
    assert abs(gap+clean(obj.star,obj.star@obj.star))<1.e-13 and np.linalg.norm(obj.star)<1.
    assert abs(clean(np.zeros(obj.q),0))<1.e-15
    def oracle(w,r2,idx):
        assert np.max(r2)<=1.+1.e-12
        f=clean(w,r2)
        if law=='midpoint':return f-np.clip(f-1.25*r2,-delta,delta)
        if law=='adverse':return f+delta-delta*np.sign(f-1.25*r2)
        return f+delta*(1-2*(idx%2))
    def ray(v,r,idx):return oracle(align(v,S)*np.asarray(r)[...,None],r*r,idx)
    X=prior.trial(d,S,obj,law,export=True)
    X={j:X[j] for j in ['Fixed35','Cal','Ray','Rev','Four']}
    p=rng.normal(size=(N,d));p/=np.linalg.norm(p,axis=1,keepdims=True)
    L=band.radius(delta)
    y=oracle(L*S[:,:k],L*L,np.arange(k))
    s=(1.25*L*L-y)/L
    X['Gate']=.25*np.sign(s)*np.maximum(0.,abs(s)-(.75*L+2*delta/L))
    def pilot(n,R):
        U=band.simplex(n)
        W=np.einsum('ij,bil->bjl',U,S[:,:n-1])
        y=oracle(R*W,R*R,np.arange(n))
        return band.direction(y,U,R)
    def confirmation(name,v,j):
        ym,yp=ray(v,-L,j),ray(v,L,j+1)
        t,m,b=band.signed(ym,yp,L,delta)
        X[name]=v*t[:,None]
        if name=='Pair':
            X['PairHalf']=v*(np.sign(t)*np.minimum(1.,.5*m))[:,None]
            return m,b
    n=k-2
    v,G=pilot(n,.63)
    m,b=confirmation('Pair',v,n)
    X['Bare']=v*np.minimum(1.,G/2.55)[:,None]
    r=np.minimum(1.,G/4)
    t,gain=solver.interval(r,ray(v,r,n),delta)
    X['One']=v*t[:,None]
    confirmation('PairShort',pilot(n,.1)[0],n)
    confirmation('Static',p,n)
    confirmation('Extra',pilot(k,.63)[0],k)
    # Each row of unknown has its own private draw of level and secondary pair.
    j=np.where(rng.random(N)<.8,0,rng.geometric(.5,N)) if c else np.zeros(N,int)
    j=np.minimum(j,16+2*d.bit_length())
    h=np.broadcast_to(solver.radius(d,c,j),(N,))
    z=k-3 if c else k-1
    y=oracle(h[:,None,None]*S[:,:z],h[:,None]**2,np.arange(z))
    w=solver.shrink(y,h[:,None],delta)
    if not c:w[np.ptp(y,axis=1)<=unit*(h*h+np.max(abs(y),axis=1))]=0.
    norm=np.linalg.norm(w,axis=1)
    u=w/np.where(norm>0,norm,1.)[:,None]
    u[norm==0,0]=1.
    r=np.minimum(1.,norm/4)
    if c:
        a,l=np.array([solver.pair(rng,delta) for _ in range(N)]).T
        ym,yp=ray(p,-a,z),ray(p,l,z+1)
        length,aux=solver.paired_move(a,l,ym,yp,delta)
        aux[aux<=unit*np.maximum.reduce([np.full(N,delta),a*a,l*l,abs(ym),abs(yp)])]=0.
    else:length=aux=np.zeros(N)
    y=ray(u,np.where(r>0,r,.5),k-1)
    t,base=solver.interval(r,y,delta)
    base[base<=unit*np.maximum.reduce([np.full(N,delta),r*r,t*t,abs(y)])]=0.
    sec=np.pad(u*np.where(base>0,t,0.)[:,None],((0,0),(0,d-z)))
    X['Unknown']=np.where((aux>base)[:,None],p*length[:,None],sec)
    names=list(X); calls=[{'Bare':k-2,'One':k-1,'Extra':k+2}.get(j,k) for j in names]
    V=np.stack([gap+clean(align(x,S),sq(x)) for x in X.values()])
    M=np.stack([np.sqrt(sq(x)) for x in X.values()])
    assert np.min(V)>=-1.e-12 and np.max(M)<=1.+1.e-12
    for name in set(names)-{'Fixed35','Rev','Four','Bare'}:
        assert np.max(V[names.index(name)]-gap)<=1.e-12,name
    assert np.max(V[names.index('Pair')]-gap+b)<=1.e-12
    assert np.max(V[names.index('Unknown')]-gap+np.maximum(aux,base))<=1.e-12
    return names,calls,V,M,np.stack((m,b,G,np.count_nonzero(w,axis=1),j,aux>base,base>0))
def diagnostic(d,gap,obj,rng,N):
    n=d//2-2
    delta=.02/np.sqrt(d)
    U=band.simplex(n)
    def run(N):
        S=rng.normal(size=(N,d))
        S/=np.linalg.norm(S,axis=1,keepdims=True)
        y=.5*obj.beta*.63**2+obj.phi((.63*S[:,:n-1]@U)[...,None])
        v,G=band.direction(y,U)
        w=(v*S[:,:n-1]).sum(axis=1)
        h=band.radius(delta)
        def f(r):return .5*obj.beta*r*r+obj.phi((r*w)[:,None])
        ym=f(-h)-delta*np.sign(w)
        yp=f(h)+delta*np.sign(w)
        t,_,_=band.signed(ym,yp,h,delta)
        assert np.max(f(t))<=1.e-13
        return np.stack((t,-f(t),G))
    return np.hstack([run(256) for _ in range(N//256)])
def main():
    rng=np.random.default_rng(int(Path('seed.txt').read_text()))
    root=Path('raw');root.mkdir(exist_ok=False)
    for d,gap,N,laws in configs():
        for obj in families(gap):
            S=sample(d,obj.q,N,rng)
            if d==128 and gap==D:
                for i in range(coby.REPS):S[i]=coby.frame(obj.q,i)
            path=root/f'{d}_{gap}_{obj.name}.npz'
            out=[trial(d,gap,S,obj,law,rng) for law in laws]
            names,calls=out[0][:2]
            assert all(o[:2]==(names,calls) for o in out)
            gaps,moves,diag=[np.stack(a) for a in zip(*(o[2:] for o in out))]
            np.savez_compressed(path,gaps=gaps,moves=moves,diag=diag,names=names,calls=calls,laws=laws,S=S)
            print(path,flush=True)
        for obj in iso(gap):
            P=diagnostic(d,gap,obj,rng,8*N)
            np.savez_compressed(root/f'check_{d}_{gap}_{obj.name}.npz',P=P)
if __name__=='__main__':main()
