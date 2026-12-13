from math import *
D=.02592;h=.385;eps=.02/sqrt(128)
def ev(R,l,t,dd,v=False):
 a=sqrt(6*D/(8*l-4-l*l));b=l*a;L=b/t;H=4*a/(3-t)
 s=L**2+H**2+(b*b+4*a*a+6*D)/(t*(3-t))
 d1=sqrt(L*L+R*R-2*h*R*L)
 d2=sqrt(H*H+R*R-2*h*R*H)
 A=d1+dd; B=sqrt(max(0,s-A*A))
 z=(A*A-B*B-L*L+H*H)/(2*(L+H))
 y=sqrt(max(0,A*A-(z+L)**2))
 val=((3-t)*max(A-d1,0)**2+t*max(B-d2,0)**2)/2
 if v:print(R,l,t,dd,a,b,L,H,A,B,z,y,R*sqrt(1-h*h),val,2*eps)
 return val
p=[2.17,1.38,.04]
def opt(R):
 for i in range(1,23):
  for j in range(4):
   for k in range(3):
    for s in [-1,1]:
     q=p.copy();q[k]+=s*2**(-i)*[1,1,.15][k]
     if ev(R,*q)<ev(R,*p):p[:]=q
 return ev(R,*p)
lo=.27;hi=.35
for i in range(20):
 m=.5*(lo+hi)
 if opt(m)<2*eps:hi=m
 else:lo=m
ev(hi,*p,True)
ev(.32,*p,True)
