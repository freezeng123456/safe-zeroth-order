"""Rational verification of the stopping-time certificate."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from window_check import Q,D,lo,hi,sqrtb,mass,N,unit
def bound(R,L):
    R,L=Q(R),Q(L)
    d0,d1=sqrtb(6*lo)[0],sqrtb(6*hi)[1]
    B=d1+L*4*hi/9
    Bmin=d0+L*4*lo/9
    b=d0/2-L*4*hi/9
    assert b>=Q('.49')*B
    E=hi/R+L*R*R/6
    # Monotone lower sum: y(B-y), y=min(.16 B,(sqrt(x)-B)_+)
    def gain(x):
        q=sqrtb(max(Q(0),x-31*E*E))[0]
        y=min(Q('.16')*Bmin,max(0,q-B))
        return y*(Bmin-y)
    g=sum(K*gain(2*D*i/N) for i,K in enumerate(mass))*unit/D
    print('R',float(R),'L',float(L),'E',float(E),'min b/B',float(b/B),'fraction lower',float(g))
    return g
if __name__=='__main__':
    assert Q(1,2)+Q(3,4)/(2-Q(3,8))==Q(25,26)
    assert Q('.49')/3>Q('.16')
    # In the m>b case t>=b/2 and q−2t>=b. Worst product vs y(B-y)
    # improves by using concavity on [b/2,(q-b)/2].
    for s in [Q(0),Q('.16')]:
        a=Q('.49')
        assert a/2*(1+s-a)>s*(1-s)
    # Decreasing difference on [0,.16]
    assert Q('.49')/2-1+Q('.32')<0
    for R,L,p in [('1','0','.0279'),('.34','0','.0225'),('.34','.25','.009'),('.28','.25','.0102'),('.22','.5','.00425')]:
        assert bound(R,L)>Q(p)>Q('.00391')
