"""Pre-test forecasts. Positive Rev-minus-X is adverse."""
import numpy as np
import csv
from pathlib import Path
dims=(64,128,192,200,256,512,1024)
def table(filename,rows):
    with open(filename,'w') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
def scalar(d,L,r):
    # Infinitesimal, unclipped, beta moments through order three.
    # The table is in original gap units.
    m=d//4
    v=L*r/4
    b=1.404
    a=-1.284*v*v
    s=m/d
    e2=s*(m+2)/(d+2)
    e3=e2*(m+4)/(d+4)
    def one(t,w):
        return w*(.5*L*t*t*v*v-L*t*r*v)
    second=one(1.156,(m-1)/d)
    rev=.5*L*v*v*(s*b*b+2*b*a*e2+a*a*e3)-L*r*v*(s*b+a*e2)+second
    return dict(d=d,L=L,radius=r,full=rev-one(1.2,.5),match=rev-one(1.2,.5-1/d),frozen=rev-second-one(1.2,s))
def predict(d,obj):
    # obj.beta is scalar isotropic curvature, obj.phi takes (...,q), obj.grad is gradient of phi
    q=obj.q
    g=-obj.grad(np.zeros((1,q)))[0]/4
    p=.25
    w=.25-1/d
    u=p*g
    n2=p*(g@g)
    b=1.404-1.284*n2
    def score(n,x):
        return .5*obj.beta*n+obj.phi(x[None,:])[0]
    def step(b,c,h):
        v=-obj.grad((h*u)[None,:])[0]/4
        return score(b*b*n2+c*c*w*(v@v),b*u+c*w*v)
    rev=step(b,1.156,1.141)
    return dict(d=d,shape=obj.name,revision=b,full=rev-score(.5*1.2**2*(g@g),.6*g),
                frozen=rev-step(1.2,1.156,1.141),still=rev-step(b,1.156,0.))
if __name__=='__main__':
    assert not Path('scalar.csv').exists()
    table('scalar.csv',[scalar(d,L,r) for d in dims for L in [1.,4.] for r in [1.,.2]])

