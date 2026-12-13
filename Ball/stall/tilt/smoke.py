"""Runtime and safety checks on both solvers, including a non-even family."""
import numpy as np
import secant, tilt

for solve in (tilt.solve,secant.solve):
    cells=0
    for seed in range(8):
        rng=np.random.default_rng(100+seed)
        for c in (0.,.02):
            for norm in (0.,.12,.32):
                # f = ||x||²/2 − g·x + sum 3*(x_i positive part)²/2.
                # Curvature is 1 on negative and 4 on positive coordinates.
                g=rng.standard_normal(128)
                g*=norm/np.linalg.norm(g)
                def clean(x):
                    return .5*(x@x)-g@x+1.5*np.sum(np.maximum(x,0.)**2)
                calls=[]
                def read(x):
                    assert np.linalg.norm(x)<=1.
                    calls.append(x)
                    return clean(x)+c/np.sqrt(128)*np.sign(x@(g+.05))
                answer=solve(read,seed=seed,c=c)
                assert answer.calls==len(calls)==64
                assert np.linalg.norm(answer.x)<=1.
                assert clean(answer.x)+answer.guaranteed<=1.e-12
                assert answer.guaranteed>=-1.e-14
                if norm==0.: assert np.linalg.norm(answer.x)==0.
                cells+=1
    print(solve.__module__,cells,'checks passed')
