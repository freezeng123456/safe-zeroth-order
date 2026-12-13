"""Budgeted 18-dimensional COBYQA. First 32 paired IDs at d=128."""
from sim import *
from scipy.optimize import minimize
def baseline(F,S,sgn,c):
    delta=c/np.sqrt(128)
    origin=F.value(0.,F.u*0.)
    last=origin
    log=[]
    def call(x):
        nonlocal last
        x=x/max(1.,np.linalg.norm(x))
        z=F.value(x@x,x@S)
        y=z-origin+sgn*delta+(delta if z<=last else -delta) if log else 0.
        if not log:assert np.linalg.norm(x)==0
        last=z
        log.append((y,z,np.linalg.norm(x)))
        return y
    def fn(x):return call(np.pad(x,(0,46)))
    result=minimize(fn,np.zeros(18),method='COBYQA',options={'maxfev':65,'initial_tr_radius':.25})
    assert result.nfev==len(log)<=65
    spare=65-len(log)
    for j in range(spare):call(.25*np.eye(64)[18+j%46])
    assert len(log)==65 and max(r[2] for r in log)<1+1.e-11
    y,z,n=min(log,key=lambda a:a[0])
    return dict(gap=z,origin=origin,status=result.status,spare=spare,
      qmax=max(r[2] for r in log),norm=n,calls=len(log)-1)
if __name__=='__main__':
    from withheld import suite
    shapes=known()+suite()
    seed=int(Path('seed.txt').read_text())
    rows=[]
    for i,F in enumerate(shapes):
        tape=Tape(seed+2*i,0,128,len(F.u),128)
        for c in NOISE:
            for j in range(32):
                rows.append(dict(shape=F.name,d=128,c=c,draw=j,**baseline(F,tape.V[j,:64],tape.sign[j],c)))
        print(F.name,len(rows),flush=True)
    save('cobyqa.csv',rows)
