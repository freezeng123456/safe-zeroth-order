"""Independent budget, site, transcript and certificate checks.
From repository root use source work/env.sh, then cd outputs/Ball/stall,
then "$PY" -B solver_check.py. No solver changes or policy selection.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path
import numpy as np
import before_rounding
import solver

norm = np.linalg.norm
tol = 3e-13
stats, maxima = Counter(), defaultdict(float)
modes = defaultdict(Counter)


def close(x,z,limit=tol):
    error = np.max(np.abs(np.asarray(x)-z))
    assert error<=limit,(x,z,error)


def scalar():
    # r=.25, C=guaranteed decrease at the site. Cover clipping, inner,
    # site, extrapolated, cap and an off-model beyond-cap arithmetic test.
    r=.25
    cases=[(-1.,0.,0.),(-.5,0.,0.),(0.,.5,.125),(.5,1.,.5),
           (1.,1.,1.),(2.,1.,2.),(4.,1.5,4.5),(14.,4.,32.),(16.,4.,40.)]
    for delta in (0.,.03125):
        for u,s,g in cases:
            C=u*r*r
            t,G=solver.interval(r,-C-2*delta,delta)
            close([t,G],[s*r,g*r*r])
        close(solver.interval(0.,-.5,delta),[0.,0.])
    print('interval analytic cases',2*(len(cases)+1))
    # Directly verify each lower bound on scalar quadratics for both signs
    # of initial offset and each paid error. Compare with the entire grid.
    ng = 0
    for L,opt,r,delta,e0,e in product((1.,2.5,4.),(-1.,0.,.2,1.),(.015625,.25,1.),
                                      (0.,.03125),(-1,1),(-1,1)):
        F=lambda t: L*t*(.5*t-opt)
        y=F(r)+delta*(e0+e)
        t,g=solver.interval(r,y,delta)
        assert 0<=t<=1 and 0<=g<=-F(t)+tol
        z=np.linspace(0.,1.,2001)
        B=-(y+2*delta)*z/r + np.where(z<=r,.5,2.)*z*(r-z)
        assert g>=B.max()-tol
        close(g,-(y+2*delta)*t/r+(.5 if t<=r else 2.)*t*(r-t))
        ng+=1
    print('interval scalar quadratic and grid checks',ng)
    count=0
    # Mixed curvature at 0, mirrored sign, and three symmetric quadratics.
    # Offsets cancel in the pair certificate. Also mirror the order of sites.
    for (L,R),g,(a,b),delta,em,ep in product(
            ((4.,1.),(1.,4.),(1.,1.),(2.5,2.5),(4.,4.)),(-.75,0.,.75),
            ((.125,.25),(.125,.375),(.5,1.),(1.,1.)),(0.,.03125,.375),
            (-1,1),(-1,1)):
        F=lambda t: .5*(L if t<0 else R)*t*t-g*t
        ym,yp=F(-a)+delta*(1+em),F(b)+delta*(1+ep)
        t,G=solver.paired_move(a,b,ym,yp,delta)
        tm,Gm=solver.paired_move(b,a,yp,ym,delta)
        close([tm,Gm],[-t,G])
        if L==4. and R==1. and g>0. and em==1 and ep==-1:
            close([t,G],[g/4,g*g/8])
        if not g:
            close([t,G],[0.,0.])
        assert g*t>=-tol and abs(t)<=abs(g)/4+tol and G>=0 and G<=-F(t)+tol
        count+=1
    print('paired_move piecewise scalar checks',count)


class Aligned(np.random.Generator):
    """Deterministic stress frame. Used only to exercise specified branches."""
    def __init__(self,selector=0,tail=False):
        super().__init__(np.random.PCG64(761))
        self.selector,self.tail=selector,tail
    def random(self):
        return .9 if self.tail else .1
    def geometric(self,p):
        assert p==.5
        return 128
    def integers(self,n):
        assert n==4
        return self.selector
    def standard_normal(self,size):
        return np.eye(*size)
    def normal(self,*,size):
        return np.eye(1,size,size-1)[0]


def shape(d,kind,rad):
    # All coordinate functions are C1 with second derivative in [1,4] a.e.
    x=np.arange(d)
    opt=np.cos(.68*x+.1)
    if kind=='pair':
        opt=np.eye(1,d,d-1)[0]
    if kind=='pilot':
        opt=np.r_[1.,-1.,np.zeros(d-2)]
    opt=opt*(rad/norm(opt))
    diag=np.linspace(1.,4.,d) if kind=='diagonal' else np.full(d,1. if kind in ('unit','hinge') else 4.)
    if kind=='hinge':
        center=.025+.015*np.sin(x)
        p=np.maximum(0.,opt-center)
        slope=opt+3*p
        def change(z):
            v=np.maximum(0.,z-center)
            return .5*(z@z)+1.5*(v@v)-z@slope
    else:
        slope=diag*opt
        def change(z):
            return z@(.5*diag*z-slope)
    assert abs(norm(opt)-abs(rad))<tol and .5*rad*rad-tol<=-change(opt)<=2*rad*rad+tol
    return change,slope


def verify(policy,d,c,seed,kind,rad,law,section):
    change,slope=shape(d,kind,rad)
    delta=c/sqrt(d)
    k=d//2
    m=k-3 if c else k-1
    start=delta*dict(exact=0,hide=1,history=-1,amplify=-1,lower=-1)[law]
    assert abs(start)<=delta and change(np.zeros(d))==0.
    sites,values=[],[]
    def read(x):
        assert x.shape==(d,) and len(sites)<k and norm(x)<=1.+tol
        q=x@x
        f=change(x)
        if law=='hide':
            e=-delta*np.sign(f-1.25*q)
        elif law=='history':
            e=delta*np.sign((values[-1] if values else 0.)+f+.02*x[0])
        elif law=='amplify':
            e=delta*np.sign(f-1.25*q)
        elif law=='lower':
            e=-delta
        else:
            assert not c
            e=0.
        y=start+f+e
        assert abs(e)<=delta and abs(y-(start+f))<=delta+tol
        sites.append(x.copy())
        values.append(y)
        return y
    ans=policy.solve(read,d,c,seed=seed)
    assert len(sites)==ans.calls==k
    X=np.array(sites)
    h=min(.5,sqrt(c/2))*2**(-ans.level/2) if c else 1.e-6
    assert 0<=ans.level<=16+2*d.bit_length()
    close(ans.radius,h)
    V=X[:m]/h
    close(V@V.T,np.eye(m))
    # Independent reconstruction of the direction and threshold by pieces.
    z=(sum(values[:m])/m-np.array(values[:m]))/h
    threshold=3*delta/h
    weights=np.where(abs(z)<=threshold,0.,
                     np.where(abs(z)>=2*threshold,z,2*(z-np.sign(z)*threshold)))
    # NumPy and scalar means can differ at the threshold or when all values
    # are equal. Use the observed reduction order to resolve these ties.
    z=(np.mean(values[:m])-np.array(values[:m]))/h
    w=np.where(abs(z)<=threshold,0.,
               np.where(abs(z)>=2*threshold,z,2*(z-np.sign(z)*threshold)))
    close(weights,w,2.e-10)
    unit=64*np.finfo(float).eps
    if policy is solver and not c and np.ptp(values[:m])<=unit*(h*h+np.max(np.abs(values[:m]))):
        w.fill(0.)
    assert np.count_nonzero(w)==ans.active
    r=min(1.,norm(w)/4)
    close(r,ans.trial)
    v=V.T@(w/norm(w)) if norm(w) else V[0]
    close(X[-1],r*v if r else .5*v)
    if r==0.:
        stats['unused trial at .5']+=1
    if r==1.:
        stats['capped trial']+=1
    if ans.level:
        stats['smaller pilot radius']+=1
    # Recompute the best scalar estimate without using the solver's helpers.
    t,G=0.,0.
    if r:
        C=-values[-1]-2*delta
        for L,lo,hi in ((1.,0.,r),(4.,r,1.)):
            s=max(lo,min(hi,r/2+C/(L*r)))
            gain=C*s/r+.5*L*s*(r-s)
            if gain>G:
                t,G=s,gain
        assert G<=-change(t*v)+tol
    P=0.
    if c:
        a,b=norm(X[m]),norm(X[m+1])
        p=-X[m]/a
        close(X[m+1],b*p)
        base=sqrt(2*delta/3)
        choices=[(min(1.,u*base),min(1.,v0*base)) for u,v0 in ((2,2),(1,2),(1,3))]
        assert any(max(abs(a-A),abs(b-B))<tol for A,B in choices)
        if max(a,b)>1.-tol:
            stats['capped pair']+=1
        bottom=(values[m]-values[m+1]-2*delta-2*a*a+.5*b*b)/(a+b)
        top=(values[m]-values[m+1]+2*delta+2*b*b-.5*a*a)/(a+b)
        assert bottom-tol<=slope@p<=top+tol
        u=min(top,max(0.,bottom))
        P=u*u/8
        px=p*(u/4)
        assert P<=-change(px)+tol
        if ans.mode=='pair':
            close(ans.x,px)
    if policy is solver:
        if G<=unit*max(delta,r*r,t*t,abs(values[-1])):
            G=0.
        if c and P<=unit*max(delta,a*a,b*b,abs(values[m]),abs(values[m+1])):
            P=0.
    if ans.mode=='secant':
        close(ans.x,t*v)
    if ans.mode=='hold':
        close(ans.x,0.)
    close(ans.guaranteed,max(P,G))
    close(ans.output,norm(ans.x))
    assert ans.output<=1.+tol and ans.guaranteed>=0
    gain=-change(ans.x)
    assert ans.guaranteed<=gain+tol
    stats['runs']+=1
    stats['paid']+=k
    stats['stationary']+=int(rad==0.)
    stats['near']+=int(abs(rad)==.02)
    stats['above tolerance']+=int(gain<-tol)
    stats['strict roundoff regressions']+=int(gain<0.)
    maxima['certificate excess']=max(maxima['certificate excess'],ans.guaranteed-gain)
    maxima['site norm']=max(maxima['site norm'],max(norm(X,axis=1)))
    maxima['output norm']=max(maxima['output norm'],ans.output)
    maxima['clean regression']=max(maxima['clean regression'],-gain)
    modes[section][ans.mode]+=1
    return X,ans


def main(policy):
    stats.clear()
    maxima.clear()
    modes.clear()
    print(policy.__name__,sha256(Path(policy.__file__).read_bytes()).hexdigest())
    for j in range(4):
        for delta in (.375,1.5):
            h=sqrt(2*delta/3)
            a,b=[(2,2),(2,2),(1,2),(1,3)][j]
            close(solver.pair(Aligned(j),delta),[min(1.,a*h),min(1.,b*h)])
    print('pair spacing and cap checks 8')
    for d in (12,13,64,128,129,256):
        before=stats.copy()
        for seed in (0,4,22):
            for c,law in ((0.,'exact'),(.02,'hide'),(.02,'history'),(.02,'lower')):
                reference=None
                for kind,rad in (('unit',0.),('hinge',0.),('diagonal',.02),('hinge',.02),
                                 ('diagonal',1.),('hinge',1.)):
                    X,ans=verify(policy,d,c,seed,kind,rad,law,law)
                    if reference is None:
                        reference=X
                    # The first k-1 sites must agree independently of objective.
                    assert np.array_equal(X[:-1],reference[:-1])
                    stats['final site changed']+=int(norm(X[-1]-reference[-1])>1.e-10)
        X,ans=verify(policy,d,0.,Aligned(),'pilot',1.,'exact','aligned')
        close([ans.trial,ans.output,ans.guaranteed],[1.,1.,2.])
        for j in range(4):
            X,ans=verify(policy,d,.02,Aligned(j),'pilot',1.,'amplify','aligned')
            assert ans.trial==1. and ans.mode=='secant'
            for rad in (-1.,1.):
                X,ans=verify(policy,d,.02,Aligned(j),'pair',rad,'hide','aligned')
                assert ans.mode=='pair' and ans.trial==0.
            X,ans=verify(policy,d,.375*sqrt(d),Aligned(j),'pair',1.,'hide','aligned')
            X,ans=verify(policy,d,.02,Aligned(j,True),'pair',1.,'hide','aligned')
            assert ans.level==16+2*d.bit_length()
        print('d',d,'calls per solve',d//2,'counts',dict(stats-before))
    print('all',dict(stats))
    print('modes',{name:dict(counter) for name,counter in modes.items()})
    print('maxima',dict(maxima))
    assert stats['runs']==558 and stats['above tolerance']==0
    if policy is solver:
        assert stats['strict roundoff regressions']==0
    print('PASS within absolute tolerance',tol)


def rounding(policy):
    # No exact stationarity promise for raw machine arithmetic. Track the
    # signed change independently of the tolerance used for other checks.
    d=128
    examples=[]
    for seed in range(50):
        ans=policy.solve(lambda x:.5*(x@x),d,0.,seed=seed)
        if ans.output:
            examples.append((seed,ans.output,ans.guaranteed,.5*(ans.x@ans.x)))
    print('Float64 exact stationary sphere at 128, seeds 0..49, positive moves',examples)
    # Admissible near-threshold stress at a stationary diagonal quadratic.
    # Force the pilot excess to about 2*h*1e-10 and hide tiny trial change
    # under the negative start offset and negative trial error.
    c=.02
    delta=c/sqrt(d)
    h=.1
    m=d//2-3
    err=delta+(3*delta+2*h*1.e-10)*m/(m-1)-.75*h*h
    assert abs(err)<=delta
    def F(x):
        return .5*(x@x)+.75*x[0]**2
    def read(x):
        e=(err if x[0]>.09 else delta) if norm(x)>.09 else -delta
        return -delta+F(x)+e
    ans=policy.solve(read,d,c,seed=Aligned())
    print('Float64 noisy stationary stress at 128',ans.mode,'trial',ans.trial,
          'output',ans.output,'guaranteed',ans.guaranteed,'actual increase',F(ans.x))
    assert F(ans.x)<tol
    def H(x):
        return .5*(x@x)+1.5*min(x[-1],0.)**2
    def pair_read(x):
        return delta+H(x)-delta*np.sign(x[-1])
    pair=policy.solve(pair_read,d,c,seed=Aligned())
    print('Float64 pair stationary stress at 128',pair.mode,'trial',pair.trial,
          'output',pair.output,'guaranteed',pair.guaranteed,'actual increase',H(pair.x))
    if policy is solver:
        assert not examples and ans.output==pair.output==ans.guaranteed==pair.guaranteed==0.
        print('PASS all stationary controls held exactly')


if __name__=='__main__':
    scalar()
    for policy in (before_rounding,solver):
        main(policy)
        rounding(policy)
