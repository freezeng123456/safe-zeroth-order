"""Exploratory replay of rejected Rev cases, using the original last block."""
from eval_rules import *
from block import choose, upper, weights
from withheld import families
def replay(S,rad,obj,law,B):
    d=128
    m=32
    delta=.02/np.sqrt(d) if law!='exact' else 0.
    h=.1 if delta else 1.e-6
    a,z,K=mat(m,not delta)
    def probe(t,r2,idx):
        f=.5*obj.beta*r2+obj.phi(t)
        if law=='adverse':
            return f+delta-delta*np.sign(f-1.25*r2)
        return f+delta*(1-2*(idx%2))
    y=probe(h*apply(S[:,:m],a,z),h*h,np.arange(m))
    Y=-apply(y-1.25*h*h,1/a,1/z)/(4*h)
    b=1.404-1.284*sq(Y)
    assert abs(b-B[-2]).max()<1.e-12
    Z=1.141*Y
    assert sq(Z).max()<.99**2
    y=probe(align(Z,S)[:,None,:]+h*S[:,m:2*m],sq(Z)[:,None]+h*h,np.arange(m,2*m))
    U=-(y-y.mean(axis=1,keepdims=True))/(4*h)
    def gap(X):return .5*obj.beta*sq(X)+obj.phi(align(X,S))+B[-1]
    candidate=clip(np.concatenate((b[:,None]*Y,1.156*U),axis=1))
    assert abs(gap(candidate)-B[names.index('Rev')]).max()<1.e-11
    w0=weights(y,h,b/1.141,1.156)
    ub,n2=upper(y,h,sq(Z),delta,w0)
    w,v=choose(y,h,sq(Z),delta,b/1.141,1.156)
    x=np.concatenate((w.sum(axis=-1,keepdims=True)*Z,h*w),axis=1)
    assert (gap(x)-B[-1]-v).max()<1.e-11 and sq(x).max()<=.99**2+1.e-11
    assert (v+.00495*sq(x)).max()<=1e-10
    prev=B[names.index('Guard')]
    use=(B[-4]==0.)&(v<0.)
    full=B[names.index('Full')]
    rev=B[names.index('Rev')]
    late=np.where(use,gap(x),prev)
    diff=late-prev
    row=dict(radius=rad,name=obj.name,law=law,n=len(S),rejected=int((B[-4]==0.).sum()),
             kept=int(((ub<0.)&(n2<=.99**2)&use).sum()),recovered=int(use.sum()),
             regress=int((late>B[-1]+1.e-12).sum()),start=B[-1].mean(),base=full.mean(),rev=rev.mean(),guard=prev.mean(),
             late=late.mean(),delta=diff.mean(),pairedSE=diff.std(ddof=1)/np.sqrt(len(diff)),
             loss=(diff>1.e-12).mean(),p95=np.quantile(diff,.95),worst=diff.max(),
             reclaimed=(prev-late).sum()/max(1e-14,(prev-rev).sum()))
    return row,np.stack((late,v,use,ub,n2))
if __name__=='__main__':
    rows=[];tapes={}
    rng=np.random.default_rng(int(Path('seed.txt').read_text()))
    for rad in [1.,.02]:
        for obj in families(rad):
            S=sample(128,obj.q,1024 if rad==1. else 256,rng)
            for rep in range(12):S[rep]=frame(128,obj.q,rep)
            tag=f'128_{rad}_{obj.name}'
            D=np.load(f'raw/{tag}.npz')['D']
            for l,B in zip(laws,D):
                r,t=replay(S,rad,obj,l,B)
                rows.append(r);tapes[tag+'_'+l]=t
                if r['rejected']:print(rad,obj.name,l,r['rejected'],r['kept'],r['recovered'],*[round(r[k],6) for k in ['guard','late','delta','worst','reclaimed']])
    table('post_block.csv',rows)
    np.savez_compressed('post_block.npz',**tapes)
