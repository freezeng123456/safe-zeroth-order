from pathlib import Path
import numpy as np
import sys
import renew
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'spectrum'),str(here.parent/'tilt'),str(here.parent)]
from panel import D,table,families
from scipy.special import betaincc
class Spread:
    def __init__(self,lo,hi,gap,name,d=128):
        self.name=name
        self.q=d//2
        self.beta=hi; self.low=lo
        self.u=np.full(self.q,np.sqrt(2*gap/(1/lo+1/hi))/np.sqrt(self.q))
        self.star=self.u/lo  # first half only, append background axis
        self.beta=hi
        self.q+=1
        self.star=np.r_[self.star,self.u[0]*np.sqrt(self.q-1)/hi]
        self.g=np.r_[self.u,hi*self.star[-1]]
    def phi(self,w):return -w@self.g+.5*(self.low-self.beta)*(w[...,:-1]**2).sum(axis=-1)
    def grad(self,w):
        r=np.zeros_like(w)-self.g
        r[...,:-1]+=(self.low-self.beta)*w[...,:-1]
        return r
def tasks(d,gap):
    return families(d,gap)+([Spread(1.,4.,gap,'wide'),Spread(2.3,3.7,gap,'medium')] if d==128 else [])
def configs():
    for d in [128,64,256]:
        for gap in ([D,.00648,.00162] if d==128 else [D]):
            yield d,gap,512 if d==128 and gap==D else 128,('exact','midpoint','alternating')+(('adverse',) if d==128 else ())
def prediction(d,gap,obj):
    g=-obj.grad(np.zeros((1,obj.q)))[0];norm=np.linalg.norm(g)
    n=(d//2-2)//2
    ms=renew.checkpoints(n)
    delta,h,B,b,E=renew.constants(d,.02,1.,0.)
    def T(m):return 1.16*B+np.sqrt(m+1)*E
    rows=[]
    for m in ms:
        def surv(x):return betaincc(m/2,(d-m)/2,min(1.,(max(0.,x)/norm)**2))
        rows.append(dict(d=d,gap=gap,shape=obj.name,gnorm=norm,m=m,threshold=T(m),
                         lower=surv(T(m)+np.sqrt(m)*E),center=surv(T(m)),
                         upper=surv(T(ms[0])-np.sqrt(m)*E)))
    return rows
if __name__=='__main__':
    rows=[]
    assert not Path('forecast.csv').exists()
    for d,gap,N,laws in configs():
        for obj in tasks(d,gap):
            assert abs(.5*obj.beta*np.linalg.norm(obj.star)**2+obj.phi(obj.star)+gap)<1.e-12
            if obj.name not in ['soft_bands','smooth_bend']:rows.extend(prediction(d,gap,obj))
    table('forecast.csv',rows)
