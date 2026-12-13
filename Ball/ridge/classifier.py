"""One final profile test with 64 paid values. Both the minimizer's length and direction are unknown."""
import numpy as np
H=1.5
A=.233
B=.541
END=A+1/6
C=H+3*B
D=.02079
R=.90
S=.92
DELTA=.00177

def phi_a(t):return 1.5*(np.maximum(0,t-A)**2-np.maximum(0,t-END)**2)
def phi_b(t):return 1.5*np.maximum(0,t-B)**2

def classify(read,rng=None):
    if rng is None:rng=np.random.default_rng()
    V,G=np.linalg.qr(rng.normal(size=(128,63)),mode='reduced')
    V*=np.where(G.diagonal()<0,-1.,1.)
    z=V@np.array([(.5*R**2-read(R*v))/(R*H) for v in V.T])
    T=np.linalg.norm(z)
    if T==0:
        read(np.zeros(128))
        return np.zeros(128)
    stat=read(S*z/T)-.5*S*S+H*S*T
    threshold=2*DELTA+H*S*D+phi_b(S*(T-D))
    if stat>threshold:return z/max(1.,T)
    return (C/(1+3*T*T))*z
