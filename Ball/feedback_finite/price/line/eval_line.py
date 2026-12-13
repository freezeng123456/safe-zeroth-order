"""Frozen calibration test. All arithmetic in shared frame coordinates."""
from predict import *
from methods import setup
from withheld_line import families
from coby_line import frame
laws=('exact','alternating','adverse')
names=['Fixed30','Fixed35','Fixed40','Norm','Match','Raw','Short','Cal','Plus','Ray','Rev','Four']
def sq(X):return np.einsum('ij,ij->i',X,X)
def align(X,S):return np.einsum('ij,ijk->ik',X,S[:,:X.shape[1],:])
def clip(X,r=.99):return X/np.maximum(1,np.sqrt(sq(X))/r)[:,None]
def sample(d,q,N,generator):
    X=generator.normal(size=(N,d,q))
    U,R=np.linalg.qr(X,mode='reduced')
    return U*np.sign(np.diagonal(R,axis1=-2,axis2=-1))[:,None,:]
def trial(d,S,obj,law,export=False):
    N=len(S)
    k=d//2
    m=d//4
    c=0. if law=='exact' else .02
    delta=c/np.sqrt(d)
    h=.1 if c else 1.e-6
    start=-.5*obj.beta*sq(obj.star[None,:])[0]-obj.phi(obj.star)
    def oracle(w,r2,idx):
        assert np.max(r2)<=1.+2.e-12
        val=.5*obj.beta*r2+obj.phi(w)
        if law=='adverse':return val+delta-delta*np.sign(val-1.25*r2)
        return val+delta*(1-2*(idx%2))
    def score(X):
        assert np.max(sq(X))<=1.+2.e-12
        return start+.5*obj.beta*sq(X)+obj.phi(align(X,S))
    def probe(b):
        A=frame_op(np.swapaxes(S[:,:b],1,2),tilt(b,c>0))
        y=oracle(h*np.swapaxes(A,1,2),h*h,np.arange(b))
        return pilot(y,h,delta)
    def cal(b):
        v,G,E=probe(b)
        r=np.minimum(1.,.5*G)
        y=oracle(r[:,None]*align(v,S),r*r,b)
        t,wish,cap=calibrate(r,y,G,E,delta)
        return v,G,t,wish,cap,r
    def correction():
        b=k-2
        eta=setup(d,c,1)[2]
        y=oracle(eta*S[:,:b],eta**2,np.arange(b))
        Z=.3*(y.mean(axis=1,keepdims=True)-y)/eta
        rr=np.sqrt(sq(Z))
        v=Z/np.where(rr==0,1.,rr)[:,None]
        v[rr==0,0]=1.
        r=np.minimum(1.,rr)
        a=offset(d,delta,r)
        z=align(v,S)
        q=oracle(r[:,None]*z,r*r,b)
        q1=oracle((r+a)[:,None]*z,(r+a)**2,b+1)
        return correct(d,delta,r,q,q1)[:,None]*v
    def fresh(X,b):
        j=X.shape[1]
        y=oracle(align(X,S)[:,None,:]+h*S[:,j:j+b],sq(X)[:,None]+h*h,np.arange(j,j+b))
        return -(y-y.mean(axis=1,keepdims=True))/(4*h)
    def previous():
        v,G,_=probe(m)
        Y=(G/4)[:,None]*v
        Z=1.141*Y
        legal=sq(Z)<=.99**2
        U=fresh(np.where(legal[:,None],Z,0.),m)
        rev=np.hstack(((1.404-1.284*sq(Y))[:,None]*Y,1.156*U))
        rev=np.where(legal[:,None],clip(rev),0.)
        steps=(1.216644508995314,1.180690595648017,1.135376729080111,1.076975732541028)
        v,G,_=probe(d//8)
        four=clip((steps[0]*G/4)[:,None]*v)
        for s in steps[1:]:four=clip(np.hstack((four,s*fresh(four,d//8))))
        return rev,four
    v,G,t,w,cap,r=cal(k-1)
    v1,G1,t1,*_=cal(k)
    X={f'Fixed{j}':np.minimum(1.,(j/100)*G1)[:,None]*v1 for j in [30,35,40]}
    X.update(Norm=np.sqrt(k/d)*v1,Match=np.minimum(1.,.35*G)[:,None]*v,
             Raw=w[:,None]*v,Short=np.minimum(w,r)[:,None]*v,Cal=t[:,None]*v,
             Plus=t1[:,None]*v1,Ray=correction())
    X['Rev'],X['Four']=previous()
    if export:return X
    D=np.stack([score(X[n]) for n in names])
    assert np.min(D)>=-1.e-11
    for j in ['Cal','Plus','Ray']:
        assert np.max(D[names.index(j)]-start)<1.e-11
    return np.vstack((D,w>cap,t>r,t==0.,np.full(N,start)))
def main():
    rng=np.random.default_rng(int(Path('seed.txt').read_text()))
    for d in [128,64,256,512,1024]:
        for rad in ([1.,.02] if d==128 else [1.]):
            N=256 if rad<1. else 1024 if d==128 else 512
            ls=laws if d==128 else laws[:2]
            for obj in families(rad):
                S=sample(d,obj.q,N,rng)
                if d==128:
                    for rep in range(12):S[rep]=frame(obj.q,rep)
                path=Path(f'raw/{d}_{rad}_{obj.name}.npz')
                if path.exists():continue
                D=np.stack([trial(d,S,obj,law) for law in ls])
                np.savez_compressed(path,D=D,laws=ls,names=names)
                print(d,rad,obj.name,flush=True)
if __name__=='__main__':main()
