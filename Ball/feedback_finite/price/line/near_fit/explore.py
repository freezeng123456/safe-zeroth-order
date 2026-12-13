from fit import *
from scipy.optimize import linprog

def solve(y,A):
    c=np.zeros(m+2); c[-1]=-1
    B=np.c_[.5*A.T**2,np.ones(m+1)]
    mat=np.c_[np.r_[B,-B],np.ones(2*(m+1))]
    rhs=delta+np.r_[y,-y]
    res=linprog(c,mat,rhs,bounds=[(1,4)]*m+[(-delta,delta),(None,None)],method='highs')
    assert res.success
    return res.x
if __name__=='__main__':
    for shape,law,obj,S,y,A in archived():
        sols=np.stack([solve(t,Q) for t,Q in zip(y,A)])
        print(shape,law,'succeed',sum(sols[:,-1]>0),'min margin',np.round(1e3*np.quantile(sols[:,-1],[0.,.5,1.]),5),flush=True)
