"""Directed rational checks for narrow.md. Python 3, standard library only."""
from fractions import Fraction as Q
from math import factorial

D, delta = Q('.00648'), Q('.00176777')  # strict upper bound on oracle tolerance
assert delta**2 > Q('.02')**2/128
sqrt127 = Q('11.2694')
assert sqrt127**2 < 127
alpha = 2*Q(61,128)*D
fixed = D*(1-Q('.00413'))  # see band_check.py

def C(x):
    return (x-1)*(4-x)/3

left, right = Q('1.1'), Q('3.9')
assert C(left) == C(right) and 8*delta < C(left)*Q('.383')**2
assert 2*D < Q('.63')**2

def estimate_error(rho, radius, eta):
    assert eta >= max(Q('.1')-rho, rho+4*delta/radius**2)

def minimum(rho, lo, hi):
    # Exact minimum of alpha*(x-rho)-8*delta*C(x) on [lo,hi].
    vertex = Q(5,2)-3*alpha/(16*delta)
    x = min(hi,max(lo,vertex))
    return alpha*(x-rho)-8*delta*C(x)

def show(tag, mse, margin, ceiling):
    upper = D-margin/8
    assert upper < ceiling < fixed
    print(tag, 'MSE upper', float(mse), 'margin lower', float(margin),
          'gap upper', float(upper), 'separation lower', float(fixed-upper))

rho, R, eta = map(Q, ('.03','.8','.07'))
estimate_error(rho,R,eta)
B, N = rho*R/sqrt127, delta/R
mse = 61*(B+N)**2
extra = eta**2/3+rho+(eta+rho)**2/(4*C(left))
margin = minimum(rho,1+rho,4-rho)-mse-8*delta*extra
assert margin > Q('.00066')
show('width .06',mse,margin,Q('.0063975'))

# Spherical mean absolute deviation. Bound pi below by Machin's formula.
def atan_partial(n,x):
    return sum((-1)**i*x**(2*i+1)/(2*i+1) for i in range(n))

pi0 = Q('3.14159')
assert 16*atan_partial(6,Q(1,5))-4*atan_partial(3,Q(1,239)) > pi0
kappa = 4**63*factorial(63)**2/(pi0*factorial(126))
factor = Q('.803')
assert 127*(2*kappa/126)**2 < factor**2

rho, R, eta = map(Q, ('.05','.63','.068'))
estimate_error(rho,R,eta)
B, N = rho*R/sqrt127, delta/R
mse = 61*(B**2+2*factor*B*N+N**2)
assert mse < Q('.001726')
cuts = list(map(Q, ('1.05','1.3','1.5','1.6','1.7','1.75','1.8','1.85','2.5','3.95')))
assert cuts[0] == 1+rho and cuts[-1] == 4-rho
margins = []
for lo,hi in zip(cuts,cuts[1:]):
    assert lo < hi
    ends = (max(left,lo-eta),min(right,hi+eta))
    cmin = min(map(C,ends))
    wmax = 1-2*cmin/3
    slope = max(abs(5-2*z) for z in ends)/3
    extra = eta**2/3+rho*wmax+(eta*slope+rho*wmax)**2/(4*cmin)
    m = minimum(rho,lo,hi)-mse-8*delta*extra
    margins.append(m)
    print('cell',float(lo),float(hi),'margin lower',float(m))
margin = min(margins)
assert margin > Q('.00027')
show('width .10',mse,margin,Q('.00644625'))

# Curvature-one diagnosis, using the smaller pilot radius for both policies.
assert R == Q('.63') and 4*delta/R**2 < Q('.1')
noise = 61*delta**2/R**2
threshold2 = 2*delta*Q('.1')**2/C(left)
p = Q('.066')
assert noise+threshold2 < 2*D*p
low = p**16
for j in range(1,17):
    low *= (64-j)/(Q('30.5')-j)
assert low < Q('5e-13')
gap = D-(alpha-noise-threshold2)/8
assert gap < Q('.005814')
print('scalar curvature 1: stall upper',float(low),'gap upper',float(gap))
