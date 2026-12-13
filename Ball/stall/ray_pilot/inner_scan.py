import numpy as np
d=.75;eps=.02/np.sqrt(128)/.05184
U=np.sqrt(.05184)
def inner(z,h,r):
    v=h*np.sqrt(1-z*z)
    M=np.sqrt(np.maximum(0,1-z*z-v*v))
    b=.6*z+.8*v
    D=np.where(b<-M,np.sqrt(M*M+b*b),np.maximum(0.,M-b)/np.sqrt(2))
    return d*b*r+np.sqrt(2)*d*r*D-d*d/3+1.5*np.maximum(0,np.sqrt(2)*d/3-r*D)**2
if __name__=='__main__':
    for z in [0,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6]:
        r=np.linspace(0,1.60,601)[:,None]
        h=np.linspace(-.342,.342,151)[None,:]
        V=inner(z,h,r)
        width=V.max(axis=1)-V.min(axis=1)
        best=width.argmax()
        print('%.2f %.4f %.4f'%(z,r[best,0],width[best]/(2*eps)), 'h',*(round(float(h[0,k]),3) for k in [V[best].argmin(),V[best].argmax()]),'first',float(r[np.argmax(width>2*eps),0]))
