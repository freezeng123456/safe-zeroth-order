"""Sec31. A paired pilot followed by a single verified secant step."""
import numpy as np
if __package__:
    from .tilt import Result, radius, check
else:
    from tilt import Result, radius, check


def solve(read, d=128, c=.02, *, R=1., seed=None):
    """Use floor((floor(d/2)-2)/2) pairs, then two verification readings."""
    if not isinstance(d,int) or d<8 or not 0<=c<=.02 or not 0<R<=1:
        raise ValueError('require integer d>=8, 0<=c<=.02 and 0<R<=1')
    n = (d//2-2)//2
    delta = c/np.sqrt(d)
    h = radius(delta)
    U,T = np.linalg.qr(np.random.default_rng(seed).standard_normal((d,n)),
                       mode='reduced')
    U *= np.where(np.diag(T)<0, -1., 1.)
    U /= np.maximum(1., np.linalg.norm(U,axis=0)*(1+16*np.finfo(float).eps))
    reports = np.array([(read(-R*u), read(R*u)) for u in U.T], float)
    if reports.shape!=(n,2) or not np.isfinite(reports).all():
        raise ValueError('bad pilot reports')
    z = U@((reports[:,0]-reports[:,1])/(2*R))
    size = np.linalg.norm(z)
    v = z/size if size else U[:,0]
    ym,yp = float(read(-h*v)),float(read(h*v))
    if not np.isfinite([ym,yp]).all():
        raise ValueError('bad verification')
    length, m, gain = check(ym,yp,h,delta)
    return Result(length*v, 2*n+2, float(m), float(gain), False)
