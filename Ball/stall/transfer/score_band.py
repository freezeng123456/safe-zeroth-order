"""Aggregate transfer trial by law and shape, Pair minus each rival."""
from models import *
from eval_band import configs,coby
from hashlib import sha256
def stats(x):
    return dict(N=len(x),mean=np.mean(x),se=np.std(x,ddof=1)/np.sqrt(len(x)),
                p95=np.quantile(x,.95),max=max(x))
def record(label,y,a,move,call):
    g=label['gap']; diff=a-y
    return {**label,**stats(y), 'calls':np.mean(call),'move':np.mean(move>1.e-12),
            'regress':np.mean(y>g+1.e-12),'worst_change':max(y)-g,
            'Pair_minus':np.mean(diff),'se_diff':np.std(diff,ddof=1)/np.sqrt(len(y)),
            'Pair_win':np.mean(diff< -1.e-12),'Pair_loss':np.mean(diff>1.e-12),
            'Pair_p95loss':np.quantile(diff,.95),'Pair_maxloss':max(diff)}
def main():
    rows=[]; checks=[]
    cb=list(csv.DictReader(open('coby.csv'))); assert len(cb)==672
    for d,g,N,laws in configs():
        for obj in families(g):
            F=np.load(f'raw/{d}_{g}_{obj.name}.npz')
            names=list(F['names']);calls=F['calls']
            assert list(F['laws'])==list(laws)
            for i,l in enumerate(laws):
                tag=dict(d=d,gap=g,shape=obj.name,law=l)
                G=F['gaps'][i]; M=F['moves'][i]
                a=G[names.index('Pair')]
                for j,method in enumerate(names):
                    rows.append(record({**tag,'method':method},G[j],a,M[j],calls[j]))
                if d==128 and g==D:
                    for rank in coby.RANKS:
                        H=[r for r in cb if r['shape']==obj.name and r['law']==l and int(r['rank'])==rank]
                        assert len(H)==12
                        for ii,r in enumerate(H):
                            assert int(r['rep'])==ii and r['frame_sha256']==sha256(F['S'][ii].tobytes()).hexdigest()
                        def get(k):return np.array([float(r[k]) for r in H])
                        rows.append(record({**tag,'method':f'COBYQA{rank}'},get('gap'),a[:12],get('norm'),get('calls')))
    for r in csv.DictReader(open('prediction.csv')):
        t,g,G=np.load(f"raw/check_{r['d']}_{r['gap']}_{r['name']}.npz")['P']
        a=stats(g);b=stats((t!=0)*1.)
        checks.append({**r,'N':a['N'],'actual_move':b['mean'],'se_move':b['se'],'actual_gain':a['mean'],
                       'se_gain':a['se'],'gap_after':float(r['gap'])-a['mean'],'min_gain':min(g)})
    table('summary.csv',rows);table('checks.csv',checks)
    print(len(rows),'cells',sum(x['N'] for x in rows),'runs',sum(int(round(x['N']*x['calls'])) for x in rows),'calls')
    print(len(checks),'diagnostics',sum(x['N'] for x in checks),'runs')
if __name__=='__main__':main()
