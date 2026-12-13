"""Extension to 62 nominated lines in blocks of total rank at most 31."""
from math import isqrt,factorial as fac
from fractions import Fraction as Q
from family_check import numerator,scale
from rectangle_check import check

def combined(N=8192):
    # Average the ideal upper sums for projection ranks 31 and 32.
    assert N%16==0
    pi_lo=Q(314159,100000)
    norm=Q(4**63*fac(63)*fac(15)*fac(48),fac(30)*fac(96))/pi_lo
    den=(2*scale)**125
    t0=N**63
    sum31=sum32=0
    def wt(i):
        root=isqrt(i*(N-i)*scale**2)+1
        return i**14*(N-i)**47*root
    mode=Q(29,124)
    for i in range(1,N+1):
        if i>9*N//16:
            cap=den
        else:
            a=isqrt(i*scale**2//N)+1
            b=isqrt((N-i)*scale**2//N)+1
            j=max(0,scale*(3*scale-4*a)//(3*b))
            cap=numerator(j+scale,2*scale,63,63)
        t1=numerator(i,N,16,48)
        sum32+=(t0-t1)*cap
        t0=t1
        if i<=mode*N: density=wt(i)
        elif i-1>=mode*N:density=wt(i-1)
        else:
            # Upper bound the factors separately in the cell containing the mode.
            density=i**14*(N-i+1)**47*(isqrt(i*(N-i+1)*scale**2)+1)
        sum31+=density*cap
    I31=norm*sum31/(N**63*scale*den)
    I32=Q(sum32,N**63*den)
    print('upper I31,I32',float(I31),float(I32),flush=True)
    ideal=(I31+I32)/2
    print('averaged ideal <',float(ideal),flush=True)
    # The earlier rectangle sum used density constant 21. Replace by 63/pi.
    p,q=check()
    bad=2*Q(p,q)*3/pi_lo
    print('62-line bad <',float(bad),'total <',float(ideal+bad))
    assert ideal<Q('.000281') and bad<Q('.000148')
    assert ideal+bad<Q('.000429')<Q('.00043')
if __name__=='__main__':combined()
