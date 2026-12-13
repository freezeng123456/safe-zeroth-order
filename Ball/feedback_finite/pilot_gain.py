"""One polynomial certificate for the conditional two-batch bound, all d in 4N from 128.
Standard library. Use exact tensor-product interpolation and Bernstein subdivision.
"""
from fractions import Fraction as F
from math import comb
p=F(1,4)
a=F(4,3)
A,B0,B1,C,T,U,K=map(F,('1.141','1.404','-.321','1.156','.086','.31','.1454'))
V=F('1.029809')
def cleared(g,z,arc):
    # g=||-grad f(0)/4||, z=1/d
    w=F(1,2)-p-z
    r=w/(1-p)
    D=a*K*(2-K)
    L=r*C*(C-2*K)
    s=(1-K)*T
    h=a*K*(U+s)
    l=r*C*(1+K-C)
    j=l-r*C*s
    pi=(p-z)/(1-2*z)
    x=(F(0),3*g,1-g,(1-g*g)/(5*g) if g else F(0))[arc]
    y2=3*g*x-x*x if arc==3 else F(0)
    norm=(x+g)**2+y2
    b=B0+B1*g*g*(p+2*z)/(p*(1+2*z))
    v=B1**2*g**4*2*(p+2*z)*(1-p)*z/(p*p*(1+2*z)**2*(1+4*z))
    J=norm-a*(2*s+2*K*U-s*s)*(x*x+y2)
    J+=p*((b*b+v)*g*g-2*b*g*(g+(1-s)*x)+2*K*U*A*g*x)
    J+=w*((C*C-2*C)*norm+2*C*s*((g+x)*x+y2))
    J+=p*((h*x+K*(b-A)*g)**2+K*K*v*g*g)/D+(1-p)*((h+j)*x+l*g)**2/(D-L)
    J+=y2*((1-p)*z*h*h/D+p*z*(h+j)**2/(D-L)+(1-2*z)*(h+(1-pi)*j)**2/(D-L*(1-pi)))/(1-z)
    den=(1+2*z)**2*(1+4*z)*(D-L)*(1-z)*((1-2*z)*D-(1-p-z)*L)
    return (V+2*z-2*J)*den*(g*g if arc==3 else 1)
def inverse(n):
    # Convert exact evaluations at j/n to Bernstein coefficients, Gaussian elimination.
    L=[]
    for i in range(n+1):
        t=F(i,n)
        L.append([comb(n,k)*t**k*(1-t)**(n-k) for k in range(n+1)]+[F(i==j) for j in range(n+1)])
    for i in range(n+1):
        L[i]=[v/L[i][i] for v in L[i]]
        for k in range(n+1):
            if k!=i:L[k]=[v-L[k][i]*u for u,v in zip(L[i],L[k])]
    return [row[n+1:] for row in L]
def apply(M,R):
    return [[sum(a*b for a,b in zip(row,col)) for col in zip(*R)] for row in M]
def split(row):
    l=[];r=[]
    while row:
        l.append(row[0]);r.append(row[-1])
        row=[(x+y)/2 for x,y in zip(row,row[1:])]
    return l,r[::-1]
def check_row(row,depth=0):
    if min(row)>=0:return depth
    assert depth<30 and row[0]>=0 and row[-1]>=0
    return max(check_row(piece,depth+1) for piece in split(row))
def certify():
    assert (1-K)*T+K<F('.28')
    assert a*K*(2-K)>p*C*(C-2*K)/(1-p)
    assert 1-p-a*(2*T+2*K*U)>0
    assert A*A*F('.75')<F('.99')**2
    assert 8*F(1,2**32)+F('8e-13')+F('2e-8')<F('1e-6')
    n=8
    M=inverse(n)
    for arc,(lo,hi) in enumerate(((0,1),(0,p),(p,1),(p,1))):
        grid=[[cleared(lo+(hi-lo)*F(i,n),F(j,128*n),arc) for i in range(n+1)] for j in range(n+1)]
        coeff=list(zip(*apply(M,list(zip(*apply(M,grid))))))
        print('arc',arc,'max bisections',max(check_row(row) for row in coeff))
if __name__=='__main__':certify()
