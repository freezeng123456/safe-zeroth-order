"""Exploratory shifted-apex screen, independent of the frozen validation.
Prints the best tuple among selected heuristic attacks on 3000 frames.
The tuple contains mean cosine, SD, positive fraction, mean gain, max gain,
then the cone slope and error parameter. No theorem uses this screen.
"""
from verify import *
rng=np.random.default_rng(161803)
def data(n,kmax):
 out=[]
 for _ in range(n//500):
  q,r=np.linalg.qr(rng.normal(size=(500,d,kmax+1)),mode="reduced")
  q=q[:,:m,:]*np.sign(r.diagonal(axis1=1,axis2=2))[:,None,:]
  q-=q.mean(axis=1,keepdims=True)
  q*=np.sqrt(m/(m-1))
  out.append(q)
 return np.concatenate(out)

def setup(req,q):
 t=q[:,:,0]
 rad=np.sqrt(1-(q[:,:,:req+1]**2).sum(axis=2))
 return t,rad,q[:,:,:req+1]

def shifted(args,off,b,law,r=.16):
 t,rad,q=args
 a=np.sqrt(1-b*b)
 c=off*s
 g=s*(2*np.sqrt(1+3*off*off)-3*off)
 def val(r,t,rad):
  p=np.maximum(0,a*abs(r)*rad+b*(r*t-c))
  k=np.maximum(0,a*(r*t-c)-b*abs(r)*rad)
  return -g*r*t + 1.5*(p*p+k*k)
 y=val(r,t,rad)
 err=sigma*np.sign(y-val(r,0,np.sqrt((d-q.shape[-1])/d))+law*t)
 y+=err
 y-=y.mean(axis=1,keepdims=True)
 proj = -np.einsum("bi,bij->bj", y, q) / np.sqrt((m/(m-1))*(y*y).sum(axis=1, keepdims=True))
 cosine=proj[:,0]
 rad = np.sqrt(1-(proj*proj).sum(axis=1))
 gamma=s/1.0001
 A=.2*gamma;B=.3125*gamma
 step=np.clip((val(-A,cosine,rad)-val(B,cosine,rad)-4*sigma-1.5*A*A)/(2*(A+B)),0,.1*gamma)
 gain=-val(step,cosine,rad)-.5*step*step
 return np.array([cosine.mean(),cosine.std(),(step>0).mean(),gain.mean(),gain.max()])

q=data(3000,32)
for req in [0,8,16,32]:
 args=setup(req,q)
 for c in [.4,.55,.7,.85]:
  best=min(((shifted(args,c,b,law),b,law) for b in [.17,.22,.26,.30,.34,.38,.42] for law in [.025,.03,.035,.04,.045,.05]), key=lambda x:x[0][3])
  print(req,c,best,flush=True)

