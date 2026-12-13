"""Two batches at d=128. Full-class safety, all-quadratic separation in all_quad.md."""
import numpy as np
if __package__:
    from .band import Result
else:
    from band import Result

def solve(read,*,seed=None):
    d=128
    delta=.02/np.sqrt(d)
    rng=np.random.default_rng(seed)
    V,R=np.linalg.qr(rng.standard_normal((d,31)),mode="reduced")
    V*=np.where(np.diag(R)<0,-1.,1.)
    # Tiny numerical guard for a hard closed-ball check.
    V/=np.maximum(1.,np.linalg.norm(V,axis=0)*(1+8*np.finfo(float).eps))
    y=np.asarray([(read(-w),read(w)) for w in V.T],float)
    if y.shape!=(31,2) or not np.isfinite(y).all():raise ValueError("bad pilot")
    z=V@((y[:,0]-y[:,1])*.5)
    norm=np.linalg.norm(z)
    v=z/norm if norm else V[:,0]
    a,b=.052,.090
    ym,yp=float(read(-a*v)),float(read(b*v))
    if not np.isfinite([ym,yp]).all():raise ValueError("bad confirmation")
    raw=ym-yp-2*delta-2*a*a+.5*b*b
    tol=64*np.finfo(float).eps*(abs(ym)+abs(yp)+2*delta+2*a*a+.5*b*b)
    m=raw/(a+b) if raw>tol else 0.
    length=min(1-8*np.finfo(float).eps,m/4)
    return Result(v*length,64,m,length*(m-2*length))

