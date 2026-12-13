"""Sec31 transfer to a bounded odd residual as in ../window.md."""
import sys
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from window_check import mass, unit, N, D, hi, lo, sqrtb

def bound(R, L):
    R,L = Q(R),Q(L)
    assert 8*hi/3<R*R<=1
    B2 = 6*hi
    zeta = L*8*hi/18
    def phi(x):
        u = max(0,x-B2)
        return u/8+(Q(5,13)-Q(1,8))*min(u,Q(13,36)*B2)
    def transformed(x):
        return phi(max(0,sqrtb(x)[0]-zeta)**2)
    f = unit*sum(transformed(2*D*j/N)*w for j,w in enumerate(mass))
    floor = (sqrtb(6*lo)[0]+L*8*lo/18)**2
    prob = 1-unit*sum(mass[:int(N*floor/(2*D))])
    penalty = Q(5,13)*31*(hi/R*sqrtb(prob)[1]+L*R*R/(2*sqrtb(Q(127))[0]))**2
    print('R',float(R),'L',float(L),'Sec31 gap upper',float(D-f+penalty),
          '% lower',float(100*(f-penalty)/D))
if __name__=='__main__':
    bound('.43','.25')
    bound('.34','.5')
