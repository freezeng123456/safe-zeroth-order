"""API checks and post hoc replay on the existing frozen transfer frames."""
from pathlib import Path
import numpy as np
import csv,sys
from guarded import solve,action,S,g,D
root=Path(__file__).resolve().parent.parent/'transfer'
sys.path.insert(0,str(root))
from cases import cases,frames
def single(f,p,law,H,seed):
    rng=np.random.default_rng(seed)
    V,R=np.linalg.qr(rng.normal(size=(128,63)),mode='reduced')
    V*=np.where(np.diag(R)<0,-1.,1.)
    v=rng.normal(size=128)
    v-=V@(V.T@v)
    v/=np.linalg.norm(v)
    Z=np.c_[V,v]
    A=np.linalg.qr(Z,mode='complete')[0]
    e,w=(np.c_[Z,A[:,64:]]@H).T
    delta=.02/128**.5
    hist=[]
    def clean(x):return x@x/2+f(x@e,x@w)
    def read(x):
        assert x@x<1+1e-12
        prev=hist[-1] if hist else 0.
        y=clean(x)
        hist.append(y)
        if law=='exact':return y
        if law=='history':return y+2*delta*(y<=prev)
        return y+delta*np.sign(x@e)
    X=solve(read,np.random.default_rng(seed))
    assert len(hist)==64 and X@X<1 and clean(X)<=1.e-12
    return clean(X)-clean(p[0]*e+p[1]*w)
def vector(F,f,p,law):
    e,w=F[:,:63,0],F[:,:63,1]
    y=.405+f(.9*e,.9*w)
    delta=.02/np.sqrt(128)
    def noise(val,t,prev):
        if law=='exact':return val
        if law=='history':return val+np.where(val<=prev,2*delta,0.)
        return val+delta*np.sign(t)
    r=(.405-noise(y,e,np.pad(y[:,:-1],((0,0),(1,0)))))/1.35
    t=np.linalg.norm(r,axis=1)
    r/=t[:,None]
    ax=np.einsum('ij,ij->i',r,e)
    az=np.einsum('ij,ij->i',r,w)
    a,b=F[:,63,0],F[:,63,1]
    v=S*ax+g*a
    z=S*az+g*b
    last=noise(D+f(v,z),v,y[:,-1])
    l,j=action(t,last)
    value=.5*(l*l+j*j)+f(l*ax+j*a,l*az+j*b)
    assert np.max(l*l+j*j)<=1 and np.max(value)<=1e-12
    return value-(.5*p@p+f(*p)),D-last
if __name__=='__main__':
    ds=np.load(root/'outcomes.npz')
    F=frames(16384)
    output=[];values=[]
    for i,(name,near,f,p) in enumerate(cases()):
        assert name==ds['names'][i]
        for j,law in enumerate(ds['laws']):
            val,J=vector(F,f,p,law)
            values.append(val)
            for r in range(3):assert abs(val[r]-single(f,p,law,F[r],73513+r))<1.e-11
            row=dict(case=name,law=law,gap=val.mean(),regress=np.mean(val>ds['origin'][i]+1e-12),
                  tie=np.mean(np.abs(val-ds['origin'][i])<1e-12),fallback=np.mean(J<.525))
            for method in ('fixed','retained','ball','one'):
                pair=val-ds['gap'][i,j,list(ds['methods']).index(method)]
                row.update({method:pair.mean(),method+'SE':pair.std(ddof=1)/128,method+'95':np.quantile(pair,.95),
                            method+'Max':pair.max(),method+'Worse':np.mean(pair>1e-12)})
            output.append(row)
    with open('replay.csv','w') as file:
        writer=csv.DictWriter(file,list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print('all 99 dense checks passed')
    print('maximum regression rate',max(r['regress'] for r in output))
    for r in output:
        if r['law']=='exact':
            print(r['case'],*[round(float(r[a]),6) for a in ('gap','tie','fallback','fixed','retained','ball')])
    np.savez_compressed('replay.npz',gaps=np.array(values))

