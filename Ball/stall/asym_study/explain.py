"""Retrospective, no new sampled frames. See README.md for the moment calculation."""
from pathlib import Path
import csv, sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/'transfer')]
from models import D, table, families
from asym import R, radii

obj = next(o for o in families(D) if o.name=='valley')
g = -obj.grad(np.zeros(obj.q))
beta = obj.beta
E = np.array([1.,2.35]) - beta
c=.02


def predict(d):
    assert d%4==0
    r = d//2-3
    p = r/d
    tau2 = E@E - E.sum()**2/d
    resid = (.5*R*R)*(r-1)*tau2/((d-1)*(d+2))
    s2 = p*(g@g+c*c/(R*R)) + resid
    q = p*(g@g)/np.sqrt(s2)
    lam = beta + p*p*((g*g)@E)/s2
    delta = c/np.sqrt(d)
    a,b,z = radii(.5*R*R*(beta+E.sum()/d),delta)
    ka = ((4-lam)*a*a + (lam-1)*b*b)/(2*(a+b))
    ks = np.sqrt(1.5*delta)
    return dict(d=d,mean_pilot_norm2=s2,z=z,q=q,ray=lam,asym_loss=ka,sym_loss=ks,
                sym_moves=int(q>ks),asym_moves=int(q>ka))


def observed(d):
    with np.load(HERE/'raw'/f'{d}_{D}_valley.npz') as f:
        i=list(f['laws']).index('alternating')
        get=lambda k:f[k][i]
        a,b,k=get('a'),get('b'),get('asym_curve_loss')
        lam=(2*(a+b)*k-4*a*a+b*b)/(b*b-a*a)
        frac=lambda name:np.mean(get('moves')[list(f['names']).index(name)]>1e-12)
        return dict(N=len(lam),norm2=np.mean(get('pilot_norm')**2),
                z=get('z').mean(),q=get('q').mean(),ray=lam.mean(),
                asym_loss=k.mean(),sym_loss=get('sym_curve_loss').mean(),
                sym_moves=frac('Pair'),asym_moves=frac('Asym4'))


def summaries():
    with open(HERE/'scores.csv') as f:
        rows=list(csv.DictReader(f))
    out=[]
    for d,g in sorted(set((int(t['d']),float(t['gap'])) for t in rows)):
        for label,laws in [('exact',['exact']),('common',['alternating','midpoint']),
                            ('noisy',['alternating','midpoint','adverse'])]:
            if label=='noisy' and d!=128:continue
            for method in ('Asym4','Pair','Sym4','Asym255','Cal'):
                sel=[t for t in rows if int(t['d'])==d and float(t['gap'])==g
                     and t['law'] in laws and t['method']==method]
                assert len(sel)==7*len(laws)
                a=lambda name:np.array([float(t[name]) for t in sel])
                out.append(dict(d=d,gap=g,laws=label,method=method,cells=len(sel),
                    mean=a('mean').mean(),largest_cell_mean=a('mean').max(),
                    move=a('move').mean(),fully_stalled_cells=sum(a('move')==0),
                    max_final_gap=a('max').max(),regress=a('regress').mean()))
    table(HERE/'groups.csv',out)


def main():
    summaries()
    rows=[]
    for d in (64,128,256,512):
        rows.append(dict(**predict(d),**{'observed_'+k:v for k,v in observed(d).items()}))
    table(HERE/'valley.csv',rows)
    # Algebra only. No out-of-range oracle calls or new frames.
    predictions=[predict(d) for d in range(64,16385,4)]
    for name in ('sym_moves','asym_moves'):
        series=[r[name] for r in predictions]
        assert series==sorted(series) and 0 in series and 1 in series
        print(name,'first positive over multiples of 4 from 64 through 16384',
              predictions[series.index(1)])
    print('d 128 noisy all shapes vs common laws:')
    with open(HERE/'groups.csv') as f:
        for a in csv.DictReader(f):
            if a['d']=='128' and a['gap']==str(D):
                print(a['laws'],a['method'],a['mean'],a['largest_cell_mean'])


if __name__=='__main__':
    main()
