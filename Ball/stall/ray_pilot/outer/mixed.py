"""Check mixed-radius rank obstructions. Python 3.8+, standard library."""
from decimal import Decimal as N, getcontext
from math import comb
getcontext().prec=48
eps=N(".02") / N(128).sqrt()
D=N(".02592")
def tail(n,h):
    assert n%2==1
    return sum(N(comb(63,j))*(h*h)**j*(1-h*h)**(63-j) for j in range((n+1)//2))
def verify(n,h,R,r0):
    k=N("2.2")
    a=(6*D/(8*k-4-k*k)).sqrt()
    b=k*a
    T=(h*(b+4*a)+(2*(b*b+6*D+4*a*a+8*h*h*a*b)).sqrt())/3
    t=(3*T+h*(b-4*a))/(2*T)
    m=3-t
    L,H=b/t,4*a/m
    A=(L*L+T*T-2*L*h*T).sqrt()
    B=(H*H+T*T-2*H*h*T).sqrt()
    C=(b*b+t*m*(L*L-A*A))/6
    assert abs(B*B-H*H-(4*a*a+6*D+6*C)/(t*m)) < N("1e-43")
    z=(A*A-B*B-L*L+H*H)/(2*(L+H))
    y=(A*A-(z+L)**2).sqrt()
    assert -L < z < H and y<R*(1-h*h).sqrt()
    A0=b*b-6*C-2*m*b*z
    Aa=4*a*a-6*D-6*C-2*m*a*z
    B0=b*b+6*C+2*t*b*z
    Ba=4*a*a+6*D+6*C+8*t*a*z
    assert abs(A0-Ba)<N("1e-43") and min(A0,Ba)>max(Aa,B0)
    assert R>h*max(L,H)
    dA=A-(R*R+L*L-2*R*L*h).sqrt()
    dB=B-(R*R+H*H-2*R*H*h).sqrt()
    assert 0<dA<t*A/3 and 0<dB<m*B/3
    outer=(m*dA*dA+t*dB*dB)/4
    inner=b*h*r0+3*r0*r0/4
    assert max(inner,outer)<eps
    p=62*tail(n,h)+tail(n,N(".60"))
    assert p<N(".00043")
    print(f"{n:2} {h:.3f} {r0:.3f} {R:.3f} {inner:.10f} {outer:.10f} {p:.12f}")
print("Exact, rank 21 =",tail(21,N(".6")))
print(" n  h     r0    R     inner error  outer error  success bound")
for n,hm,Rm,r0m in [(1,416,336,13),(5,491,367,11),(11,564,398,10),(15,603,415,9),(19,640,431,9),(21,671,445,8)]:
    verify(n,N(hm)/1000,N(Rm)/1000,N(r0m)/1000)
assert N(".285")*N(".385")*N(".014")+3*N(".014")**2/4 < eps
