from fit import *
def Qmatrix(A):
    p=A[:,:,-1]
    v=p/np.linalg.norm(p,axis=1)[:,None]
    P=v[:,:,None]*v[:,None,:]
    Q=np.concatenate((I[None,:,:]-P,v[:,None,:]),axis=1)
    return Q
def fit(y,A):
    M=Qmatrix(A)
    B=.5*(M@A)**2
    scale=B.sum(axis=1)
    lo,hi=intervals(y,A)
    t=.5*(lo.max(axis=1)+hi.min(axis=1))
    raw=(y-t[:,None])/scale
    lam=np.clip(raw,1.001,3.999)
    margin=lambda l: delta-np.max(np.abs(y-t[:,None]-np.einsum('ni,nij->nj',l,B)),axis=1)
    err0=margin(lam)
    for j in range(5):
        e=raw-np.einsum('ni,nij->nj',lam,B)/scale
        lam=np.clip(lam+e,1.001,3.999)
    err1=margin(lam)
    return err0,err1
if __name__=='__main__':
    for shape,law,obj,S,y,A in archived():
        e0,e1=fit(y,A)
        print(shape,law,sum(e0>0),round(e0.min()*1e3,4),sum(e1>0),round(e1.min()*1e3,4))
