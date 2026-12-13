from forecast import *
import csv
def stats(v):
    return dict(mean=v.mean(),se=v.std(ddof=1)/np.sqrt(len(v)),p95=np.quantile(v,.95),worst=v.max())
def main():
    prediction=list(csv.DictReader(open('forecast.csv')))
    cells=[];paired=[];checks=[];counts=[]
    for d,gap,N,laws in configs():
        n=(d//2-2)//2
        for obj in tasks(d,gap):
            F=np.load(f'raw/{d}_{gap}_{obj.name}.npz')
            assert list(F['laws'])==list(laws)
            names=list(F['names'])
            for i,law in enumerate(laws):
                tag=dict(d=d,gap=gap,shape=obj.name,law=law)
                G=F['gaps'][i];C=F['calls'][i];M=F['moves'][i]
                H=F['diag'][i]
                for j,name in enumerate(names):
                    v=G[j]
                    cell={**tag,'method':name,'N':N,'calls':C[j].mean()}
                    cells.append({**cell,**stats(v),'move':np.mean(M[j]>1.e-12),'improve':np.mean(v<gap-1.e-12),
                                  'regress':np.mean(v>gap+1.e-12),'max_excess':v.max()-gap})
                    for base in ['Renew1','Renew28']:
                        delta=G[names.index(base)]-v
                        paired.append({**cell,'reference':base,**stats(delta),'win':np.mean(delta< -1.e-12),
                                      'loss':np.mean(delta>1.e-12)})
                for j,name in enumerate(['Renew1','Renew28']):
                    stop,rank=H[2*j:2*j+2]
                    assert np.all(rank==np.where(stop==n,n,2*n-stop-3))
                    early=stop<n
                    change=G[names.index(name)]-G[names.index('Continue'+name[5:])]
                    assert np.all(abs(change[~early])<1.e-12)
                    counts.append({**tag,'method':name,'N':N,'early':early.mean(),'rank':rank.mean(),
                        'rank_se':rank.std(ddof=1)/np.sqrt(N),'pairs':stop.mean(),
                        'early_delta':change[early].mean() if np.any(early) else None})
                if law=='midpoint':
                    for row in prediction:
                        if float(row['gap'])!=gap or int(row['d'])!=d or row['shape']!=obj.name:continue
                        y=(H[0]<=int(row['m'])).mean()
                        lower,upper=float(row['lower']),float(row['upper'])
                        # An endpoint outside the printed interval is assessed
                        # against sampling variance at that endpoint.
                        se=lambda p:np.sqrt(p*(1-p)/N)
                        flag=int(y<lower-3*se(lower) or y>upper+3*se(upper))
                        checks.append({**row,'N':N,'observed':y,'diff':y-float(row['center']),'outside':flag})
    assert len(checks)==len(prediction)
    for name,rows in [('scores',cells),('paired',paired),('stops',counts),('checkpoints',checks)]:table(name+'.csv',rows)
    print(len(cells),'cells',sum(r['N'] for r in cells),'outputs',round(sum(r['N']*r['calls'] for r in cells)),'logical calls')
    print(len(checks),'forecasts',sum(r['outside'] for r in checks),'flags')
if __name__=='__main__':main()
