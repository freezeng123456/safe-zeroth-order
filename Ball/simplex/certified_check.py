"""Fixed edge cases, known negative control and random smooth objectives."""
from certified import robust_step,nearest_box
import numpy as np

def edges():
    A=.25*np.array([[1,.6],[0,.8]])
    y=np.array([.5,2])*.25**2
    assert np.all(nearest_box(y,np.array([.25,.25]),0.)==0.)
    g=np.linalg.solve(A.T,y-1.25*.25**2)
    assert np.linalg.norm(g/2.5)<1
    st=robust_step(A,y)
    print('incompatible endpoint boxes',st)
    assert g@st.point+1.25*st.point@st.point<=st.change_upper<-.00163
    assert st.change_upper-1.e-8<=st.relaxed_lower<=st.change_upper
    A=np.array([[1,-.8,0],[0,.6,0],[0,0,1.e-6]])
    y=np.array([.5,2,.5e-12])
    st=robust_step(A,y)
    print('regression from audit',st)
    assert not np.any(st.point)
    st=robust_step(np.eye(2),[3203/1020,-67/68],radius=.99)
    assert st.dual_minimizer_norm>1.
    assert np.linalg.norm(st.point)<=.99+1.e-12
    print('radius qualification',st)
    # Shared offset, individual intervals each contain a possible stationary fit.
    y=np.array([.45,2.05])
    st=robust_step(np.eye(2),y,.03)
    assert st.change_upper<0.
    print('incompatible origin offsets',st)
    st=robust_step(np.eye(1)*1.e-6,[-4.e-6+2.e-12],radius=.99)
    assert .98<=np.linalg.norm(st.point)<=.99+1.e-12
    for A in [np.zeros((2,1)),np.ones((2,2)),np.eye(3)*2]:
        try:robust_step(A,np.ones(A.shape[1]))
        except ValueError:continue
        assert False
def random():
    rng=np.random.default_rng(121427)
    moved=0;total=0;negative=False;positive=False
    for n in (2,4,9,17):
        d=n*2
        for shape in ('orth','tilt','obtuse'):
            for radius in (0.,.005,.1,.8):
                for delta in (0.,.0002,.01):
                    for rep in range(4):
                        a=np.linalg.qr(rng.normal(size=(d,n)),mode='reduced')[0]
                        if shape=='tilt':a=a+.4*a.mean(axis=1,keepdims=True)
                        if shape=='obtuse':a[:,0]-=.7*a[:,1]
                        a*=10**rng.uniform(-2.,-.2,size=(1,n))/np.linalg.norm(a,axis=0)
                        V=np.linalg.qr(rng.normal(size=(d,d)))[0]
                        u=rng.normal(size=(d,));u*=radius/np.linalg.norm(u)
                        def f(x):
                            z=V.T@(x-u)
                            return .5*z@z+1.5*np.maximum(z,0.)@np.maximum(z,0.)
                        z=f(np.zeros(d))
                        signs=rng.choice([-1.,1.],n)
                        y=np.array([f(ai)-z for ai in a.T])+delta*(rng.choice([-1.,1.])+signs)
                        st=robust_step(a,y,delta,iterations=16,radius=.99)
                        assert np.linalg.norm(st.point)<=.99+5.e-11
                        assert f(st.point)-z<=st.change_upper+5.e-11
                        assert st.relaxed_lower<=st.change_upper+5.e-11
                        if radius==0:assert st.change_upper==0.
                        if st.change_upper<0:
                            moved+=1
                            t=np.linalg.lstsq(a,st.point,rcond=None)[0]
                            positive|=np.any(t>1.e-5);negative|=np.any(t< -1.e-5)
                        total+=1
    assert positive and negative and moved>100
    print('mixed geometry and sign checks',total,'moves',moved)
if __name__=='__main__':edges();random()
