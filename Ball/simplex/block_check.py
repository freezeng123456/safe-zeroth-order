from block import *
from stationary import produce,PLANS
def fixtures():
    for d,rad,seed,noisy in [(2048,0.,103,False),(2048,.006,109,True),(4096,.01,110,True)]:
        A,y,delta,result,gap=produce(d,rad,seed,noisy)
        i=0
        def check(x):
            nonlocal i
            assert np.allclose(A[:,i],x,atol=2e-12,rtol=1e-10)
            i+=1
            return y[i-1]
        sol,upperbound=solve_late(check,d,seed=seed)
        assert i==d//2 and sol.rejected and gap(sol.x)-gap(0.)<=upperbound+1e-13
        print(d,'seed',seed,'calls',i,'start',gap(0.),'proposal',gap(result.anchors[-1]),'returned',gap(sol.x),'upper',upperbound,'gain fraction',(gap(0.)-gap(sol.x))/(gap(0.)-gap(result.anchors[-1])))
def randomized():
    rng=np.random.default_rng(221243)
    passed=moved=0
    for b in [2,3,8,32,80]:
        d=2*b
        for h in [.002,.05,.1]:
            for delta in [0.,1.e-4,.003]:
                for _ in range(50):
                    a=rng.uniform(-.5,2.)
                    t=rng.uniform(0.,2.)
                    z=np.zeros(d);z[-1]=rng.uniform(0.,.8)
                    A=z[:,None]+h*np.eye(d,b)
                    u=rng.normal(size=d)
                    u*=rng.uniform(0.,1.)/np.linalg.norm(u)
                    R=np.linalg.qr(rng.normal(size=(d,d)))[0]
                    def f(x):
                        q=R@(x-u)
                        return .5*(q@q)+1.5*np.sum(np.maximum(0,q)**2)
                    y=np.array([f(x)-f(0.) for x in A.T])+delta*(rng.choice([-1,1])+rng.choice([-1,1],b))
                    w=weights(y,h,a,t)
                    v,r=upper(y,h,z@z,delta,w)
                    assert abs(r-np.linalg.norm(A@w)**2)<1.e-10
                    assert f(A@w)-f(0.)<=v+1.e-10
                    wc=best_centered(y,h,delta)
                    assert abs(wc.sum()-1.)<1.e-10
                    assert upper(y,h,z@z,delta,wc)[0]<=upper(y,h,z@z,delta,weights(y,h))[0]+1.e-10
                    w,v=choose(y,h,z@z,delta,a,t)
                    assert np.linalg.norm(A@w)<=.99+1.e-10
                    assert f(A@w)-f(0.)<=v+1.e-10 and v<=0.
                    moved+=int(v<0)
                    passed+=1
    print('random',passed,'moves',moved)
if __name__=='__main__':
    fixtures()
    randomized()
