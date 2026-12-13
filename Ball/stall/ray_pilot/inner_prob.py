from inner_scan import *
from scipy.special import betaincc
from scipy.integrate import quad
# Bad success cost given one axial pair, conditional projection p_u including output axis
# a² given a,b fixed. In complement, remaining u-coordinates have uniform marginal
# since we need not condition on the other locations individually.
def cost(z,t):
    x=np.sqrt(1-z*z)
    a=.8*z-.6*t*x;b=.6*z+.8*t*x
    return (31*63/np.pi)*x*(max(0.,1-a*a-b*b))**62*betaincc(15.5,48,max(0.,(.36-a*a)/(1-a*a)))
def area(l,r,t):
    return quad(lambda z:2*quad(lambda u:cost(z,u)+cost(z,-u),t,.8,epsabs=1.e-13)[0],l,r,epsabs=1.e-12)[0]
if __name__=='__main__':
    for t in [.30,.31,.32,.33,.34,.35,.36,.37]:
        print(t,*['%.2g'%area(l,r,t) for l,r in [(0,.1),(.1,.2),(.2,.25),(.25,.30),(.30,.35),(.35,.4),(.4,.45),(.45,.6)]])
    for z in [.4,.43,.45,.46,.48,.5,.54]:
        print('z',z,'%.5g'%area(z,.8,0))
