"""Independent ambient oracle replay of the first twelve d=128 tapes.

From repository root: source work/env.sh; cd outputs/Ball/feedback_finite/transfer
"$PY" dense.py > dense.log
The low-rank implementation is read unchanged. Python return hooks observe
its sufficient statistics for each probe, independently of its final scores.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import eval_rules as low
from withheld import families
from step import robust_step

d, m, K, reps = 128, 32, 64, 12
steps = (1.216644508995314, 1.180690595648017, 1.135376729080111, 1.076975732541028)
pilot_indices = dict(Full=(2,), Long=(2,), Match=(0,3), Still=(0,3),
                     Frozen=(0,1), Rev=(0,1), Guard=(0,1), ZeroGuard=(0,1),
                     Old=(0,4), Four=(5,6,7,8), OrthGuard=(9,10))
norm = np.linalg.norm

def record_low(S, obj, law, near):
    # trial() shares identical blocks between algorithms. Grab each block once.
    probes, guards = [], []
    def watch(frame,event,result):
        if event == 'return':
            local = frame.f_locals
            if frame.f_code.co_name=='probe':
                probes.append((local['t'], np.broadcast_to(local['r2'],result.shape),
                               local['idx'],result))
            if frame.f_code.co_name=='guard':
                guards.append(result)
    def trace(frame,event,arg):
        if (frame.f_code.co_filename == low.trial.__code__.co_filename
            and frame.f_code.co_name in ('probe','guard')):
            frame.f_trace_lines = False
            return watch
    old = sys.gettrace()
    sys.settrace(trace)
    try:
        points = low.trial(d,S,obj,law,near,export=True)
    finally:
        sys.settrace(old)
    assert len(probes)==9+2*int(near and law!='exact')
    assert len(guards)==1+int(near and law!='exact')
    return points, probes, guards

def cap(x):
    return x*min(1.,.99/max(norm(x),1.e-300))

class Objective:
    """The first q fixed ambient axes carry the non-isotropic part."""
    def __init__(self,obj,law):
        self.obj,self.law = obj,law
        self.delta = 0. if law=='exact' else .02/np.sqrt(d)
        self.start = self.delta if law=='adverse' else 0.
        self.opt = np.pad(obj.star,(0,d-obj.q))
        self.tilt = obj._gradient(obj.star)
        self.zeroG = obj._value(np.zeros(obj.q))
        assert self.clean(np.zeros(d)) == self.start
        assert norm(self.opt)<=1+2.e-15 and norm(self.grad(self.opt))<1.e-15
    def clean(self,x):
        w,r = x[..., :self.obj.q],x[..., self.obj.q:]
        return self.start+(self.obj._value(w)-self.zeroG)-w@self.tilt+.5*self.obj.beta*np.sum(r*r,axis=-1)
    def grad(self,x):
        q = self.obj.q
        return np.r_[self.obj._gradient(x[:q])-self.tilt,self.obj.beta*x[q:]]

class Replay:
    def __init__(self,F,frame,meth,rep,trace,metrics,counts):
        self.F,self.V,self.meth,self.rep,self.trace = F,frame,meth,rep,trace
        self.h = 1.e-6 if not F.delta else .1
        self.paid,self.batches = 0,0
        self.obs,self.counts = metrics,counts
        self.zero = 0.  # provided separately from the 64 paid readings
        assert abs(self.zero-F.clean(np.zeros(d)))<=F.delta
    def check(self,key,err):
        self.obs[key]=max(self.obs[key],float(np.max(np.abs(err))))
    def read(self,X):
        # Each row of X is a full query. The replies use only the current
        # point and paid index, with the origin reported zero separately.
        F=self.F
        j=np.arange(self.paid+1,self.paid+len(X)+1)
        assert X.shape[1]==d and j[-1]<=K
        r2=(X**2).sum(axis=1)
        self.check('site_norm',np.sqrt(r2))
        assert max(r2)<=1.+1.e-14
        clean=F.clean(X)
        if F.law=='adverse':
            noise=-F.delta*np.sign(clean-F.start-1.25*r2)
        elif F.law=='alternating':
            noise=F.delta*(-1.)**(j-1)
        else:
            noise=np.zeros(len(j))
        y=clean+noise
        assert np.max(abs(y-clean))<=F.delta+5.e-16
        # Trace is used to audit the batch only after calculating all replies.
        p=pilot_indices[self.meth][self.batches]
        t,r,idx,ylow=self.trace[p]
        assert np.array_equal(j,idx+1)
        self.check('site_active',X[:,:F.obj.q]-t[self.rep])
        self.check('site_norm2',r2-r[self.rep])
        self.check('reply',y-ylow[self.rep])
        self.batches+=1
        self.paid+=len(j)
        return y
    def pilot(self,b):
        V=self.V[:,:b]
        if self.F.delta and self.meth!='OrthGuard':
            G=np.full((b,b),(.1*b-1)/(b-1))
            np.fill_diagonal(G,1.)
            w,U=np.linalg.eigh(G)
            A=V@((U*np.sqrt(w))@U.T)
        else:
            A=V
        self.sites=self.h*A
        self.y=self.read(self.sites.T)
        Y=np.linalg.lstsq(self.sites.T,-.25*(self.y-self.zero-1.25*self.h**2),rcond=None)[0]
        self.E0=(.75*self.h**2+2*self.F.delta)*np.sqrt(b)/(4*np.linalg.svd(self.sites,compute_uv=False)[-1])
        e=norm(Y+.25*V@(V.T@self.F.grad(np.zeros(d))))
        assert e<=self.E0+2.e-10
        self.check('pilot_err_ratio',e/self.E0)
        return Y
    def fresh(self,z,b):
        V=self.V[:,self.paid:self.paid+b]
        y=self.read(z[None,:]+self.h*V.T)
        C=np.eye(b)-np.ones((b,b))/b
        W=-V@(C@y)/(4*self.h)
        self.E1=(.75*self.h**2+self.F.delta)*np.sqrt(b)/(4*self.h)
        e=norm(W+.25*V@C@(V.T@self.F.grad(z)))
        assert e<=self.E1+4.e-10
        self.check('fresh_err_ratio',e/self.E1)
        return W
    def run(self,guards):
        name=self.meth
        if name in ('Full','Long'):
            return cap((1.2 if name=='Full' else 1.4)*self.pilot(K))
        if name=='Four':
            z=cap(steps[0]*self.pilot(16))
            for t in steps[1:]:
                z=cap(z+t*self.fresh(z,16))
            return z
        Y=self.pilot(m)
        if name=='Old':
            z=cap(1.211199*Y)
            return cap(z+1.131483*self.fresh(z,m))
        b=1.404-1.284*(Y@Y)
        if name in ('Match','Still'):
            W=self.fresh(np.zeros(d),m)
            return cap(1.2*(Y+W) if name=='Match' else b*Y+1.156*W)
        z=1.141*Y
        legal=norm(z)<=.99
        W=self.fresh(z if legal else np.zeros(d),m)
        if name in ('Rev','Frozen'):
            return cap((b if name=='Rev' else 1.2)*Y+1.156*W) if legal else np.zeros(d)
        X=b*Y+1.156*W
        D=2*(X@X)-4*(X@(Y+W))+4*(abs(b)*norm(Y)*self.E0+1.156*norm(W)*(self.E1+.375*norm(b*Y-z)))
        accept=legal and norm(X)<=.99 and D<=0.
        rec=guards[int(name=='OrthGuard')]
        assert legal==rec[2][self.rep] and accept==rec[-1][self.rep]
        self.check('step',b-rec[1][self.rep,0])
        if legal:
            assert self.F.clean(X)-self.F.start<=D+2.e-10
        self.counts[name+'_accept']+=int(accept)
        self.counts[name+'_illegal']+=int(not legal)
        if accept:
            return X
        if name=='ZeroGuard':
            return np.zeros(d)
        # Reuse the existing fallback implementation with full ambient
        # columns, rather than passing the simulator's 32x32 matrix.
        ans=robust_step(self.sites,self.y,self.F.delta,iterations=12)
        assert self.F.clean(ans.point)-self.F.start<=ans.change_upper+1.e-12
        moved=norm(ans.point)>0
        self.counts[name+'_recovery']+=int(moved)
        assert moved==(norm(rec[6][self.rep])>0)
        return ans.point

def complete(S,i):
    # O.T @ [e_1,...,e_q] = S. Complete S conditionally by random QR.
    U=np.random.default_rng(8203+i).normal(size=(d,d-S.shape[1]))
    Q,R=np.linalg.qr(np.column_stack((S,U)))
    O=(Q*np.sign(np.diag(R))).T
    assert np.max(abs(O[:S.shape[1]].T-S))<1.e-14
    assert np.max(abs(O.T@O-np.eye(d)))<1.e-14
    return O

def report(obs,ct):
    print(' '.join(f'{k}={v:.6g}' for k,v in sorted(obs.items())))
    print(' '.join(f'{k}={v}' for k,v in sorted(ct.items())))

def main():
    total=Counter()
    worst=defaultdict(float)
    for rad in (1.,.02):
        for obj in families(rad):
            S=np.stack([low.frame(d,obj.q,i) for i in range(reps)])
            Vs=[complete(s,i) for i,s in enumerate(S)]
            path=Path(f'raw/128_{rad}_{obj.name}.npz')
            D=np.load(path)['D'] if path.exists() else None
            for l,law in enumerate(low.laws):
                F=Objective(obj,law)
                points,probes,guards=record_low(S,obj,law,rad<1.)
                if D is None:
                    ref=low.trial(d,S,obj,law,rad<1.)
                else:
                    ref=D[l,:,:reps]
                obs=defaultdict(float)
                ct=Counter()
                for i,O in enumerate(Vs):
                    assert guards[0][-1][i]==ref[-4,i]
                    assert (norm(guards[0][6][i])>0 and not guards[0][-1][i])==ref[-3,i]
                    assert abs(F.start-F.clean(F.opt)-ref[-1,i])<2.e-15
                    if len(guards)==2:
                        ct['alternative_recovery_mismatch']+=int((norm(guards[1][6][i])>0 and not guards[1][-1][i])!=ref[-3,i])
                        ct['alternative_step_mismatch']+=int(abs(guards[1][1][i,0]-ref[-2,i])>1.e-12)
                    for j,name in enumerate(low.names):
                        if name=='OrthGuard' and len(guards)==1:
                            continue
                        run=Replay(F,O,name,i,probes,obs,ct)
                        x=run.run(guards)
                        assert run.paid==K and run.batches==len(pilot_indices[name])
                        assert norm(x)<=.99+1.e-14
                        run.check('output_norm',norm(x))
                        run.check('output_err',norm(x-O[:,:K]@points[name][i]))
                        gap=F.clean(x)-F.clean(F.opt)
                        run.check('gap_err',gap-ref[j,i])
                        if name.endswith('Guard'):
                            assert F.clean(x)<=F.start+1.e-12
                        ct['runs']+=1
                        ct['paid']+=run.paid
                        ct['archived']+=int(D is not None)
                print(rad,obj.name,law)
                report(obs,ct)
                total.update(ct)
                for key,v in obs.items():
                    worst[key]=max(worst[key],v)
    print('Overall')
    report(worst,total)
    assert worst['output_err']<1.e-8 and worst['gap_err']<1.e-8
    assert worst['reply']<1.e-9 and worst['site_active']<1.e-9 and worst['site_norm2']<1.e-9
    assert total['runs']==2976 and total['paid']==2976*64
    print('PASS')


def stress():
    from withheld import _quadratic
    for obj in (families()[1],_quadratic('aligned_iso4',4.,[4.],[1.],1.)):
        for law in low.laws:
            F=Objective(obj,law)
            S=np.eye(d)[None,:,:obj.q]
            points,probes,guards=record_low(S,obj,law,False)
            assert not guards[0][2][0]
            stats=defaultdict(float)
            counts=Counter()
            for name in ('Frozen','Rev','ZeroGuard','Guard','Old','Four'):
                run=Replay(F,np.eye(d),name,0,probes,stats,counts)
                x=run.run(guards)
                assert run.paid==K and norm(x)<=1+1.e-14
                assert norm(x[:K]-points[name][0])<1.e-8
                if name in ('Frozen','Rev','ZeroGuard'):
                    assert norm(x)==0.
                if name=='Guard':
                    assert F.clean(x)<F.start
                    r=norm(x)
            print('stress',obj.name,law,'max_site',stats['site_norm'],
                  'Guard_norm',r,'cap_exceeded',r>.99)

def audit_archive():
    # For all d except 128 every nonzero fallback was on a tilted frame
    # with zero dual iterations. This leaves exactly two candidates to bound.
    # For 128-dimensional cases exploit known curvature in the pilot subspace.
    rng=np.random.default_rng(int(Path('seed.txt').read_text()))
    moved=bounded=replayed=near=0
    maxcheap=maxdual=maxreplay=maxnear=0.
    minmargin=np.inf
    for dim in (128,64,192,200,256,512,1024):
        db=dim//4
        for rad in ([1.,.02] if dim==128 else [1.]):
            n=256 if rad<1 else (1024 if dim==128 else 512)
            for obj in families(rad):
                data=np.load(f'raw/{dim}_{rad}_{obj.name}.npz')
                assert list(data['names'])==low.names
                if dim==128:
                    S=low.sample(dim,obj.q,n,rng)
                    for i in range(12):
                        S[i]=low.frame(dim,obj.q,i)
                    P=S[:,:db]
                    grad=norm(P@obj.grad(np.zeros(obj.q)),axis=1)
                    curvature=obj.beta-(obj.beta-1)*np.linalg.svd(P,compute_uv=False)[:,0]**2
                    r=np.clip(grad/curvature,.99,1.)
                    lower=.5*curvature*r*r-grad*r
                for arr,law in zip(data['D'],data['laws']):
                    active=arr[-3].astype(bool)
                    moved+=int(active.sum())
                    if rad<1 and law!='exact':
                        other=arr[low.names.index('OrthGuard')]
                        assert np.all(other==arr[-1])
                        near+=n
                        maxnear=max(maxnear,rad+np.sqrt(2*max(other)))
                        h=.1
                        F=Objective(obj,law)
                        w=h*P
                        y=F.start+obj._value(w)-F.zeroG-w@F.tilt+.5*obj.beta*(h*h-np.sum(w*w,axis=-1))
                        if law=='alternating':
                            y+=F.delta*(-1.)**np.arange(m)
                        else:
                            y-=F.delta*np.sign(y-F.start-1.25*h*h)
                        orth_b=1.404-1.284*np.sum(((y-1.25*h*h)/(4*h))**2,axis=-1)
                        print('OrthGuard',obj.name,law,'tilted_mean_step',arr[-2].mean(),
                              'orthogonal_mean_step',orth_b.mean())
                    if not active.any():
                        continue
                    assert law!='exact' and db>10
                    if dim!=128:
                        radius=np.sqrt((1.404-arr[-2,active])/1.284)
                        maxcheap=max(maxcheap,max(radius))
                        maxdual=max(maxdual,1.6*max(radius))
                        bounded+=int(active.sum())
                        continue
                    change=arr[low.names.index('Guard')]-arr[-1]
                    margin=lower-change
                    ruled_out=active & (margin>1.e-9)
                    minmargin=min(minmargin,np.min(margin[ruled_out],initial=np.inf))
                    bounded+=int(ruled_out.sum())
                    unverified=active & ~ruled_out
                    if unverified.any():
                        X=low.trial(d,S[unverified],obj,law,rad<1.,export=True)['Guard']
                        t=(X[:,None,:]@S[unverified,:K,:]).squeeze(1)
                        score=.5*obj.beta*np.sum(X*X,axis=1)+obj.phi(t)
                        np.testing.assert_allclose(score,change[unverified],rtol=0.,atol=1.e-12)
                        maxreplay=max(maxreplay,max(norm(X,axis=1)))
                        replayed+=len(X)
                        print('fallback replay',dim,obj.name,law,len(X),max(norm(X,axis=1)))
    assert moved==bounded+replayed
    assert max(maxcheap,maxdual,maxreplay,maxnear)<.99
    print('Archive nonzero tilted fallback',moved,'bounded',bounded,'replayed',replayed)
    print('Other dimensions max cheap bound',maxcheap,'max dual bound',maxdual)
    print('d128 minimum excluded change margin',minmargin,'max replay norm',maxreplay)
    print('d128 near noisy OrthGuard',near,'max norm bound',maxnear)
    print('PASS archived caps. Exception on extra aligned test noted above.')

if __name__=='__main__':
    main()
    stress()
    audit_archive()
