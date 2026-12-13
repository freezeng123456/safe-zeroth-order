import numpy as np
from scipy.special import betaincc
a,Q=np.meshgrid(np.arange(.4,2.95,.02),np.arange(1,400,1)/100)
C=(3-a)/(6*a); alpha=C*Q**2; A=1/6-alpha
def value(p):
 l=np.sqrt(p/(1-p))
 q=np.maximum(Q,3*l/(3-a))
 L=l*l/(2*a)
 # b(z)=L(1-z)^2 -z²/6+z*((1-z)*q*l/a + C*z*q*q - C*q*q +alpha)
 B1=q*l/a-C*q*q+alpha-2*L
 B2=-1/6+C*q*q-q*l/a+L
 Z=np.clip(-.5*B1/np.minimum(B2,-1.e-10),0.,1.)
 B=L+Z*(B1+Z*B2)
 W=np.where(l*Q/a<=2*A,A+B,100.)
 I=np.unravel_index(W.argmin(),W.shape)
 return W[I],a[I],Q[I],A[I],B[I],Z[I]
for p in [.06,.08,.09,.10,.11,.12,.13,.14,.15,.16,.17,.18,.19,.2,.22,.24,.28,.31,.38,.44,.5,.58]:
 w,*args=value(p); print('p',p,'maxD %.5g'%(2*.02/np.sqrt(128)/w),'fixed %.5g'%(64*betaincc(.5,63.5,p)),*[round(i,4) for i in args])
