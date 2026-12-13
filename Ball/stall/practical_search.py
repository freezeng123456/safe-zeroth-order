from scipy.special import betaincc
import numpy as np
from math import *
d=128;delta=.02/sqrt(d)
x=np.linspace(.01,.99,5000)
def calc(D):
    r=betaincc(15.5,48.5,x)
    B=sqrt(6*delta)
    q=np.sqrt(np.maximum(0,2*D*x-31*delta**2))
    m=np.maximum(q-B,0)
    step=np.minimum(m/2,B/4)
    gain=step*(q-2*step)
    v=(np.diff(gain)*r[1:]).sum()/D
    def fixed(a):
        b=4*delta-D/3
        if b<=0:return 1.
        r=a/(3-a)
        # b=L+L²(r-1)²/(4(d0+Lr))
        Z=np.roots([(r+1)**2/4,D/3-b*r,-b*D/3])
        L=np.max(Z)
        p=L*a/(D+L*a)
        return 32*betaincc(.5,63.5,p)
    c1=1.5*2*delta/(2*D+1.5*2*delta)
    c2=1.5*3.732*delta/(2*D+1.5*3.732*delta)
    fixed2=32*betaincc(.5,63.5,c1)+64*64*65/4*betaincc(.5,63.5,c2)
    f=min((fixed(j/100),j/100) for j in range(150,300))
    print(D,'%.4g'%v,'%.3g'%f[0],f[1],'%.3g'%fixed2)
for j in [120,130,140,145,150,155,160,165,167,170,172,175,180,190,200,220,240,260,280,300]:calc(j/10000)
