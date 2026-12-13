"""Prespecified statistical reductions plus per-pair crossing tables."""
from forecast import *
from withheld import suite
from pathlib import Path
from collections import Counter
def load_csv(path):
    with open(path) as f:return list(csv.DictReader(f))
TOL=1.e-12
def stats(x):
    return dict(n=len(x),mean=np.mean(x),se=np.std(x,ddof=1)/np.sqrt(len(x)),
                p95=np.quantile(x,.95),worst=x.max())
def paired(x):
    a=stats(x)
    return dict(**a,wins=np.sum(x < -TOL),losses=np.sum(x>TOL))
def individual(x,o):
    return dict(**stats(x),start=np.mean(o),regressions=np.sum(x>o+TOL),
        p95_change=np.quantile(x-o,.95),worst_change=np.max(x-o))
def verdict(pred,x,se):
    if abs(x)<=max(TOL,2*se):return 'open'
    return 'hit' if pred*x>0 and abs(pred)>TOL else 'miss'
def raw_for(d):
    table=np.load(f'draws/{d}.npz')
    return {(s,float(c),m):row.T for (s,c,m),row in zip(table['labels'],table['values'])}
def summarize(inc_cobyqa=False):
    new=suite()
    shapes=known()+new
    pred={(r['shape'],int(r['d']),float(r['c']),r['method'],r['minus']):float(r['forecast'])
          for path in ['known_prediction.csv','fresh_prediction.csv'] for r in load_csv(path)}
    primary=[('Rec2','Fixed'),('Rec4','Fixed'),('Rec2','Sched2'),('Rec4','Sched4')]
    singles,pairs,noise,cb,cbi=[],[],[],[],[]
    if inc_cobyqa:comparison=load_csv('cobyqa.csv')
    for d in DIMS:
        data=raw_for(d)
        for F in shapes:
            s=F.name
            for c in NOISE:
                case=dict(shape=s,d=d,c=c)
                for m in METHODS:
                    gap,peak,norm,start=data[s,c,m]
                    assert np.max(peak)<=1+1.e-10 and np.max(norm)<=1+1.e-10
                    if m in ('Ray','Safe'):assert np.all(gap<=start+TOL)
                    singles.append(dict(**case,method=m,**individual(gap,start)))
                    if c:noise.append(dict(**case,method=m,**paired(gap-data[s,0.,m][0])))
                for m,n in PAIRS:
                    contrast=data[s,c,m][0]-data[s,c,n][0]
                    stats=paired(contrast)
                    v=pred[s,d,c,m,n]
                    pairs.append(dict(**case,method=m,minus=n,**stats,pred=v,
                          verdict=verdict(v,stats['mean'],stats['se'])))
                if d==128 and inc_cobyqa:
                    selected=[r for r in comparison if r['shape']==s and float(r['c'])==c]
                    assert [int(r['draw']) for r in selected]==list(range(32))
                    baseline=np.array([float(r['gap']) for r in selected])
                    cbi.append(dict(**case,method='COBYQA',**individual(baseline,start[:32])))
                    for m in METHODS:
                        cb.append(dict(**case,method=m,minus='COBYQA',**paired(data[s,c,m][0][:32]-baseline)))
    if inc_cobyqa:
        save('baseline_paired.csv',cb)
        save('baseline_summary.csv',cbi)
        return
    save('summary.csv',singles)
    save('paired.csv',pairs)
    save('noise.csv',noise)
    scores=[]
    names=[f.name for f in new[:-1]]
    for c in NOISE:
        for sel in [primary]+[[p] for p in primary]:
            cells=[r for r in pairs if r['shape'] in names and r['c']==c and (r['method'],r['minus']) in sel]
            n=Counter(r['verdict'] for r in cells)
            nr=n['hit']+n['miss']
            scores.append(dict(c=c,method=sel[0][0] if len(sel)==1 else 'all',minus=sel[0][1] if len(sel)==1 else 'all',
                 hits=n['hit'],miss=n['miss'],unresolved=n['open'],cells=len(cells),accuracy=n['hit']/max(nr,1),
                 mae=np.mean([abs(r['mean']-r['pred']) for r in cells])))
    save('score.csv',scores)
    crosses=[]
    for f in shapes:
        for c in NOISE:
            for m,n in PAIRS:
                grid=[r for r in pairs if (r['shape'],r['c'],r['method'],r['minus'])==(f.name,c,m,n)]
                assert tuple(r['d'] for r in grid)==DIMS
                def first(k,l=0):return next((r['d'] for r in grid if r[k]<-TOL-l*r['se']),'-')
                sign=''.join('?' if r['verdict']=='open' else ('+' if r['mean']>0 else '-') for r in grid)
                crosses.append(dict(shape=f.name,c=c,method=m,minus=n,forecast=first('pred'),first=first('mean'),
                   resolved=first('mean',2),signs=sign))
    save('crossings.csv',crosses)
if __name__=='__main__':
    import sys
    summarize('--cobyqa' in sys.argv)
