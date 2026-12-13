"""Combine the overlapping profile partitions and check all probability calculations."""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from noise_check import upper,lower as noise_lower
from fixed import lower
from fractions import Fraction as Q
def scores(name,lo,hi):
    data=np.loadtxt(name)
    assert np.array_equal(data[:,0],np.arange(lo,hi)) and np.all(np.isfinite(data))
    assert (data[:,2]>=65/256+data[:,1]-1.e-12).all()
    return data[:,2]
if __name__=='__main__':
    upper()
    assert __debug__
    s=np.r_[scores('left.log',0,2),scores('weighted.log',0,200)[1:195],scores('right.log',390,400)]
    # 2/400+194/200+10/400=1.
    print('upper including print allowance',max(s)+1.e-11)
    assert max(s)+1.e-11<.25383
    a,b=lower(),noise_lower()
    print('fixed lower (all c)',float(a),'(c=.02)',float(b),'rank 63',65/256)
    assert a>Q('.25386') and b>Q('.25482')

