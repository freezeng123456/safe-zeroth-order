"""Dense vs reduced, including all paid readings."""
from sim import *
from recursive import recursive
from split import fixed
from methods import radial
from numpy.linalg import norm
from scipy.linalg import null_space

class TapeInput:
    def __init__(self,Q,d):
        self.Q=iter(Q)
        self.d=d
    def normal(self,size):
        V=next(self.Q)
        assert V.shape==size
        return V.copy()
def check(F,d,i):
    q=len(F.u)
    tape=Tape(217,i,d,q,1)
    rng=np.random.default_rng(786+i)
    # Columns of S have prescribed first d rows in a canonical coordinate system.
    S=tape.V[0]
    assert np.linalg.norm(S.T@S-np.eye(q))<1.e-12
    worst=0.
    for c in NOISE:
        for m in ['Fixed','Rec2','Rec4','Ray']:
            value,ys=solve(tape,F,c,m,True)
            b,_,h,_,_=layout(d,c,m)
            Q=[]
            n=0
            for count in b:
                V=tape.block(n,count)[0]
                j=n+count-1
                raw=S[j:]
                z=V.sum(axis=0)/np.sqrt(count)
                a=raw@np.linalg.solve(raw.T@raw,z)
                g=rng.normal(size=d-j)
                g-=raw@np.linalg.solve(raw.T@raw,raw.T@g)
                a=a+g/norm(g)*np.sqrt(max(0,1-a@a))
                C=np.eye(d)[:,n:j+1].copy()
                C[:,count-1]=0.
                C[j:,-1]=a
                v=np.ones(count)/np.sqrt(count)
                v[-1]-=1.
                v/=norm(v)
                R=C-2*np.outer(C@v,v)
                assert np.max(abs(R.T@S-V))<1.e-11
                Q.append(R)
                n=j
            columns=TapeInput(Q,d)
            delta=c/np.sqrt(d)
            vals=[]
            origin=F.value(0.,np.zeros(q))
            last=origin
            def call(x):
                nonlocal last
                assert norm(x)<1+1.e-11
                z=F.value(x@x,x@S)
                r=z-origin+tape.sign[0]*delta+(delta if z<=last else -delta)
                last=z
                vals.append(r)
                return r
            if m=='Fixed':x=fixed(call,d,c,rng=columns)
            elif m=='Ray':x=radial(call,d,c,rng=columns)
            else:x=recursive(call,d,c,blocks=int(m[-1]),rng=columns)
            assert len(vals)==d//2
            diff=max(np.max(np.abs(ys[0]-vals)),abs(value[0]-F.value(x@x,x@S)))
            worst=max(worst,diff)
            assert diff<1.e-10,(d,F.name,i,c,m,diff)
    return worst
if __name__=='__main__':
    tests=known()
    if '--fresh' in sys.argv:
        from withheld import suite
        tests=suite()
    for f in tests:
        print(f.name,max(check(f,d,i) for i in range(6) for d in (64,128)))
