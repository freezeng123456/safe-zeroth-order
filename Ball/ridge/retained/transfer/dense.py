"""Full vector oracle cross-checks independent of reduced query arithmetic."""
from study import *
from solver import solve
from continuous import continuous
from responsive import scalar_action
def dense(seed,F):
    rng=np.random.default_rng(seed)
    V,M=np.linalg.qr(rng.normal(size=(128,63)),mode='reduced')
    V*=np.where(M.diagonal()<0,-1.,1.)
    v=rng.normal(size=128)
    for _ in range(2):v-=V@(V.T@v)
    v/=np.linalg.norm(v)
    M=np.column_stack((V,v))
    P=np.linalg.qr(M,mode='complete')[0]
    Q=np.column_stack((M,P[:,64:]))
    e,w=(Q@F).T
    def one(g,p,law,name):
        delta=(0 if law=='exact' else .02)/np.sqrt(128)
        calls=[]
        def clean(x):return x@x/2+g(x@e,x@w)
        def read(x):
            assert x@x<=1+1.e-12
            f=clean(x)
            prev=calls[-1] if calls else 0.
            calls.append(f)
            if law=='sign':return f+delta*np.sign(e@x)
            if law=='history':return f+delta*(2 if f<=prev else 0)
            return f
        if name in ('retained','ball','segment','verify65','without'):
            values=[]
            def wrapped(x):
                y=read(x)
                values.append(y)
                return y
            x=solve(wrapped,np.random.default_rng(seed))
            if name=='without':x-=v*(x@v)
            if name in ('segment','ball','verify65'):
                ref=x if name=='verify65' else .96*u+.16*v
                obs=read(ref) if name=='verify65' else values[-1]
                cap=max(0.,min(1.,1.-2*(obs+2*delta)/(ref@ref)))
                a=max(0.,min(cap,(x@ref)/(ref@ref)))
                center=a*ref
                if name=='ball':
                    ub=a*(obs+2*delta)-.5*a*(1-a)*(ref@ref)
                    r=max(0.,1.-np.sqrt(max(0.,1.+ub/2)))
                    x=center+min(1.,r/max(np.linalg.norm(x-center),1.e-250))*(x-center)
                else:x=center
        elif name=='one':
            x=continuous(read,np.random.default_rng(seed))
        else:
            n=62 if name=='two' else 64
            y=M[:,:n]@np.array([(.405-read(.9*d))/1.35 for d in M[:,:n].T])
            r=np.linalg.norm(y)
            unit=y/r
            if name=='two':
                s=scalar_action(lambda t:read(t*unit),s0,gain,.5,2,delta,128,None)
            elif name=='fixed80':s=.8
            else:
                lo,hi=0.,1.
                for _ in range(54):
                    a=(lo+hi)/2
                    h=1.5-3*(1-mix)*np.clip(r*a-.233,0,1/6)-3*mix*max(0,r*a-.541)
                    if a>r*h:hi=a
                    else:lo=a
                s=hi
            x=s*unit
        assert len(calls)==(65 if name=='verify65' else 64)
        assert np.linalg.norm(x)<=1.+1.e-11
        return x,clean(x)-clean(p[0]*e+p[1]*w)
    count=0
    for case,near,g,p in cases():
        for law in laws:
            acts=simulate(g,p,F[None],law,True)
            for name in methods:
                n,s,b=acts[name]
                x,y=one(g,p,law,name)
                if name=='one':u=x/np.linalg.norm(x)
                # Compare the full-space item's length, hidden coordinates and gap.
                val=simulate(g,p,F[None],law)[0][methods.index(name),0]
                assert abs(y-val)<2.e-11,(case,law,name,y,val)
                assert abs(np.linalg.norm(x)-np.hypot(s[0],b[0]))<2.e-11
                count+=1
    return count

if __name__=='__main__':
    print(sum(dense(518+j,F) for j,F in enumerate(frames(3))),'dense transcripts checked')

