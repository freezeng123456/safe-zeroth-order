"""Recompute the witness in outer.md, with only the Python standard library."""
from decimal import Decimal as N, getcontext
from math import comb
getcontext().prec = 48
D = N(".02592")
eps = N(".02") / N(128).sqrt()
h, R, k, t, A = map(N, [".385", ".318", "2.08", "1.39", ".345"])
m = 3 - t
a = (6*D / (8*k - 4 - k*k)).sqrt()
b = k*a
assert abs(6*D - (8*a*b - 4*a*a - b*b)) < N("1e-43")
assert 6*D > 3*a*a + (b-a)**2 and 0 < a < b < 4*a < 1
L, H = b/t, 4*a/m
C = (b*b + t*m*(L*L-A*A))/6
B = (H*H + (4*a*a+6*D+6*C)/(t*m)).sqrt()
z = (A*A-B*B-L*L+H*H) / (2*(L+H))
y = (A*A - (z+L)**2).sqrt()
assert -L < z < H and y < R*(1-h*h).sqrt()
A0 = b*b-6*C-2*m*b*z
Aa = 4*a*a-6*D-6*C-2*m*a*z
B0 = b*b+6*C+2*t*b*z
Ba = 4*a*a+6*D+6*C+8*t*a*z
assert abs(A0-Ba) < N("1e-43") and min(A0,Ba) > max(Aa,B0)
assert R > h*max(L,H)
dA = A - (R*R+L*L-2*R*L*h).sqrt()
dB = B - (R*R+H*H-2*R*H*h).sqrt()
assert 0 < dA < t*A/3 and 0 < dB < m*B/3
lo, hi = -t*dB*dB/2, m*dA*dA/2
assert hi-lo < 2*eps
def cap_upper(x):
    # A rational lower bound on pi and one integration by parts.
    norm = N(4**63) / (N("3.14159")*comb(126,63))
    z = 1-x*x
    return norm * z**63 * z.sqrt() / (127*x)
p0 = cap_upper(N(".6"))
p = 124*cap_upper(h)+p0
assert p < N(".00043")
print("Noisy equatorial witness")
for name in ("a b L H C B z y A0 Aa B0 Ba dA dB lo hi eps p0 p").split():
    print(f"{name:>8} = {globals()[name]:.16g}")
print("half width =", (hi-lo)/2, "center =", (hi+lo)/2)
print("Exact common exterior")
k = N("2.25")
a = (6*D / (8*k-4-k*k)).sqrt()
b = k*a
P = b+4*a
r0 = (P+(32*a*b).sqrt())/3
S = b+(3*r0-P)/2
U = 3*r0-S
t = S/r0
C = (b*b+2*U*b-S*U)/6
assert S>b and U>4*a and abs(6*C - (S*U-6*D-4*a*a-8*S*a)) < N("1e-43")
print("radius =", r0, "t =", t, "C =", C)
