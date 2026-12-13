"""Compare the unshifted 31-pair certificate after changing only the final step."""
import sys
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from window_check import mass, unit, N, D, hi
B2 = 6*hi
def phi(x):
    u = max(0,x-B2)
    return u/8+(Q(5,13)-Q(1,8))*min(u,Q(13,36)*B2)
# Lower sum using the lower endpoint projection and the pathwise error bound.
gain = unit*sum(phi(2*D*j/N-31*hi*hi)*w for j,w in enumerate(mass))
print('Sec31 gap upper',float(D-gain))
print('Sec31 reduction % lower',float(100*gain/D))
assert gain/D>Q('.028')
