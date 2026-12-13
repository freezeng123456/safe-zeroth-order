"""Frozen equal-call transfer test, plus one labelled 65-call guard."""
from pathlib import Path
from cases import cases,frames
import numpy as np
import csv,sys
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/'retained'),str(root/'price'),str(root)]
from solver import action as mixed
from predict import length,equilibrium,s0,gain
from continuous import action as first
laws=('exact','history','sign')
methods=('fixed','fixed80','one','two','retained','without','segment','ball','verify65')
mix=equilibrium(128,64)[0]
N=16384

def capped(dot,n2,obs,delta):
    return np.maximum(0.,np.minimum.reduce([dot/n2,np.ones_like(obs),1-2*(obs+2*delta)/n2]))

def guards(s,b,obs,delta):
    n2=.96**2+.16**2
    a=capped(.96*s+.16*b,n2,obs,delta)
    U=a*(obs+2*delta)-a*(1-a)*n2/2
    R=np.maximum(0.,1-np.sqrt(np.maximum(0.,1+U/2)))
    x,y=a*.96,a*.16
    D=np.hypot(s-x,b-y)
    r=np.minimum(1.,R/np.maximum(D,1.e-300))
    return (x,y),(x+r*(s-x),y+r*(b-y))

def simulate(g,p,F,law,details=False):
    delta=(0 if law=='exact' else .02)/np.sqrt(128)
    fstar=.5*(p@p)+g(*p)
    E=F[:,:64,0]
    W=F[:,:64,1]
    def reply(y,t,prev):
        if law=='exact':return y
        if law=='history':return y+delta+np.where(y<=prev,delta,-delta)
        if law=='sign':return y+delta*np.sign(t)
        raise ValueError
    pilot=.405+g(.9*E,.9*W)
    report=reply(pilot,E,np.pad(pilot[:,:-1],((0,0),(1,0))))
    a=(.405-report)/1.35
    res={}; acts={}
    for n in (62,63,64):
        y=a[:,:n]
        T=np.linalg.norm(y,axis=1)
        Y=y/np.where(T>0,T,1.)[:,None]
        Y[T==0,0]=1.
        et=np.einsum('ij,ij->i',Y,E[:,:n])
        wt=np.einsum('ij,ij->i',Y,W[:,:n])
        e2,w2=(E[:,n],W[:,n]) if n<64 else (0.,0.)
        def val(s,b=0.):
            t,z=s*et+b*e2,s*wt+b*w2
            return .5*(s*s+b*b)+g(t,z)
        def buy(s,b,prev):
            y=val(s,b)
            return reply(y,s*et+b*e2,prev),y
        def out(name,s,b=0.):
            assert np.max(s*s+b*b)<=1+1e-12
            res[name]=val(s,b)-fstar
            if details:acts[name]=(n,np.broadcast_to(s,T.shape),np.broadcast_to(b,T.shape))
        prev=pilot[:,n-1]
        if n==64:
            out('fixed',length(T,mix))
            out('fixed80',.8)
        if n==62:
            step=max(1/128,(4*delta/3)**.5)
            yp,fplus=buy(s0+step,0.,prev)
            ym,_=buy(s0-step,0.,fplus)
            a0=(2*gain)**.5
            out('two',np.clip(s0-np.clip((yp-ym)/(2*step),-a0,a0)/np.sqrt(2.5),0.,1.))
        if n==63:
            check,_=buy(.92,0.,prev)
            out('one',np.where(T>0,first(T,check-.5*.92**2+1.5*.92*T),0.))
            obs,last=buy(.96,.16,prev)
            s,b=mixed(T,obs)
            out('retained',s,b)
            out('without',s)
            seg,ball=guards(s,b,obs,delta)
            out('segment',*seg)
            out('ball',*ball)
            final,_=buy(s,b,last)
            n2=np.maximum(1.e-300,s*s+b*b)
            mult=capped(n2,n2,final,delta)
            out('verify65',mult*s,mult*b)
    if details:return acts
    return np.stack([res[name] for name in methods]),-fstar

def write(path,rows):
    with open(path,'w') as file:
        writer=csv.DictWriter(file,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summary(d):
    names,l,M=d['names'],d['laws'],d['methods']
    rows=[];pairs=[]
    for i,case in enumerate(names):
        for j,law in enumerate(l):
            base=d['origin'][i]
            data=d['gap'][i,j]
            for u,meth in enumerate(M):
                y=data[u]
                rows.append(dict(case=case,law=law,method=meth,calls=65 if meth=='verify65' else 64,
                     origin=base,gap=y.mean(),se=y.std(ddof=1)/len(y)**.5,p95=np.quantile(y,.95),
                     worst=y.max(),regress=(y>base+1.e-12).mean(),tie=(abs(y-base)<=1.e-12).mean()))
                if meth not in ('retained','ball','segment','verify65'):continue
                for v,other in enumerate(M):
                    if v==u:continue
                    x=y-data[v]
                    pairs.append(dict(case=case,law=law,method=meth,other=other,mean=x.mean(),
                        se=x.std(ddof=1)/len(x)**.5,loss=(x>1.e-12).mean(),win=(x< -1.e-12).mean(),
                        p95=np.quantile(x,.95),worst=x.max()))
    write('cells.csv',rows)
    write('pairs.csv',pairs)

def study():
    bank=cases()
    F=frames(N)
    raw=np.empty((len(bank),len(laws),len(methods),N))
    orig=[]
    for i,(name,near,g,p) in enumerate(bank):
        for j,law in enumerate(laws):
            raw[i,j],base=simulate(g,p,F,law)
        orig.append(base)
        print(name,'saved',flush=True)
    assert np.min(raw)>-1.e-12
    np.savez_compressed('outcomes.npz',names=[r[0] for r in bank],laws=laws,methods=methods,gap=raw,origin=orig)
    summary(np.load('outcomes.npz'))
if __name__=='__main__':study()

