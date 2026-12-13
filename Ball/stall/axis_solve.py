import numpy as np
from scipy.optimize import minimize
def evaluf(c,p,more=False):
    a,b,t,rho,W=c
    l=np.sqrt(p);h=np.sqrt(1-p)
    m=1-t+rho
    x=np.array([-a*l,a*h]);y=np.array([b*l,b*h])
    o=np.array([1.,0.]);d=np.array([[1.,-t,0],[-t,1+2*rho,-m],[0,-m,W]])
    if W<=0 or np.linalg.det(d)<=0 or 1+2*rho<=t*t:return -1e5
    L=np.stack([(1-t)*o+t*x-y,rho*(o-x),m*x+(W-m)*o])
    v=-3*np.linalg.solve(d,L[:,0])
    w=-3*np.linalg.solve(d[:2,:2],L[:2,1])
    F=np.stack([v,np.r_[w,0]],axis=1)
    result=(a+b)*l-1.5*a*a+.5*(L*F).sum()-W/2
    if more:
        py,q,z=F
        print('coeff',c,'slack',result,'eta',W-m,'gradients',F.round(7).tolist())
        print('coords',[(x-o-q/3).round(7).tolist(),(y-o-py/3).round(7).tolist()])
        print('det',np.linalg.det(np.stack((py-z,q-z))),'ratio',q[1]/py[1],'sym', np.array([l-3*a-np.dot(q,[-l,h]),l-np.dot(py,[l,h])]))
    return result
def solve(p):
    f=lambda c:-c[-1]
    a=np.array([.34,.85,.25,.02,1.])
    res=minimize(f,a,method="SLSQP",constraints=[dict(type='ineq',fun=lambda c:evaluf(c,p)),dict(type='ineq',fun=lambda c:c[4]-(1.-c[2]+c[3]))],bounds=[(0,4),(0,4),(0,1),(0,5),(.001,6)],options=dict(ftol=1.e-13,maxiter=400))
    print(p,res.success,res.message)
    evaluf(res.x,p,True)
    return res.x
if __name__=='__main__':
    for p in [.48,.5,.6,.69,.706,.72,.75,.8,.86]:solve(p)

