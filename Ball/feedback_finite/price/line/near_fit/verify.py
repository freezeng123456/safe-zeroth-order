"""Exact integer check of all witnesses, including transfer to ideal pilot geometry.

The input archive stores IEEE binary64 arrays. np.load only reads the arrays.
Acceptance checks use Python integers. Decimal summaries are rounded for display.
"""
from pathlib import Path
import csv
from math import isqrt
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
W=1<<80
m=63
D=isqrt(W*W//320000)  # D/W <= delta
assert D*D*320000 <= W*W < (D+1)**2 *320000

def integer(x):
    num,den=float(x).as_integer_ratio()
    assert W%den==0
    return num*(W//den)

def pilot_checks(X):
    # Binary pilot A=(alpha I+beta 11')/W, ideal eigenvalues h*a,h*b
    # with squared values 567/62000 and 63/1000, respectively.
    beta=integer(X[0,1])
    alpha=integer(X[0,0])-beta
    assert X.shape==(m,m)
    for i in range(m):
        for j in range(m):
            assert integer(X[i,j])==beta+(i==j)*alpha
    for c,a,b in [(alpha,567,62000),(alpha+m*beta,63,1000)]:
        assert c>0 and abs(c*c*b-a*W*W)*10**16 < b*W*W
        # c/W + sqrt(a/b)>0.1, so absolute eigenvalue error < 1e-15.
        assert c*20>W and 400*a>b
    return alpha,beta

def verify(alpha,beta,Y,U,T,L):
    y=list(map(integer,Y))
    u=list(map(integer,U))
    t=integer(T)
    lam=list(map(integer,L))
    assert len(y)==len(lam)==m+1 and len(u)==m
    assert all(W<=l<=4*W for l in lam)
    q=sum(ui*ui for ui in u)
    assert 0<25*q<W*W
    # Exact algebra for a pilot column x_j=(alpha e_j+beta 1)/W,
    # z=W^2 u_real' x_j, P=I-u u'/q. Error denominators are 2 W^3 q^2.
    denom=2*W**3*q*q
    errors=[abs(t)*denom//W]
    ss=sum(lam[:-1])
    sv=sum(u)
    c=sum(l*ui for l,ui in zip(lam,u))
    b=sum(l*ui*ui for l,ui in zip(lam,u))
    for j in range(m):
        z=alpha*u[j]+beta*sv
        # 2 A' u_real = 1/80 - y to a residual below 1e-15 per entry.
        assert abs(160*z-W**2+80*y[j]*W)*10**15 < 80*W*W
        base=alpha*(alpha+2*beta)*lam[j]+beta*beta*ss
        cross=alpha*lam[j]*u[j]+beta*c
        hz=q*q*base-2*q*z*cross+z*z*(b+q*lam[-1])
        errors.append(abs(2*W*W*q*q*(t-y[j])+hz))
    errors.append(abs(2*W*W*(t-y[-1])+lam[-1]*q)*q*q)
    biggest=max(errors)
    floor_margin=D*denom//W-biggest
    assert floor_margin*10**7 > 44*denom
    return errors.index(biggest),floor_margin/denom,(D-abs(t))/W,(D*denom//W-max(errors[1:]))/denom

def main():
    with np.load(HERE/'witnesses.npz') as file:
        data={k:file[k] for k in file.files}
    alpha,beta=pilot_checks(data['pilot'])
    rows=[]
    for i in range(len(data['y'])):
        j,margin,origin,paid=verify(alpha,beta,*(data[k][i] for k in ['y','u','t','lam']))
        assert abs(margin-data['margin'][i])<1e-14
        shape,law,rep=(str(data['shape'][i]),str(data['law'][i]),int(data['rep'][i]))
        rows.append(dict(shape=shape,law=law,rep=rep,worst_site=j,margin=margin,origin_slack=origin,paid_slack=paid))
    assert len(rows)==2560
    counts=Counter((r['shape'],r['law'],r['rep']) for r in rows)
    assert counts==Counter((s,l,i) for s in ('split','ladder','ramp','crossed','shells')
                           for l in ('alternating','adverse') for i in range(256))
    with (HERE/'margins.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('Verified',len(rows),'of',len(rows),'strict stationary fits. No inconclusive rows.')
    for col in ['margin','origin_slack','paid_slack']:
        print('min',col,min(rows,key=lambda r:r[col]))
    print('PASS')
if __name__=='__main__':
    main()
