from pathlib import Path
import numpy as np
from shapes import suite

def cases():
    out=[]
    for q in (0.,.25,.5,.75,1.):
        def g(t,z,q=q):
            a,b=.233,.541
            return (-1.5*t+1.5*((1-q)*(np.maximum(0.,t-a)**2-np.maximum(0.,t-a-1/6)**2)
                        +q*np.maximum(0.,t-b)**2))
        p=np.array([(1+2.123*q)/(1+3*q),0.])
        out.append(('profile%d'%round(100*q),False,g,p))
    return out+suite()

def frames(n):
    rng=np.random.default_rng(int(Path(__file__).with_name('seed.txt').read_text()))
    x=rng.normal(size=(n,128,2))
    a,b=x[:,:,0],x[:,:,1]
    a/=np.linalg.norm(a,axis=1)[:,None]
    b-=a*np.einsum('ij,ij->i',a,b)[:,None]
    b/=np.linalg.norm(b,axis=1)[:,None]
    return x
