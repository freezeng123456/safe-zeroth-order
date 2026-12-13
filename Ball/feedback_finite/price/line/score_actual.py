"""Compute prespecified contrasts and record all paired tails."""
from eval_line import *
def rows(path):
    with open(path) as f:return list(csv.DictReader(f))
def stats(v):
    return dict(n=len(v),mean=v.mean(),se=v.std(ddof=1)/np.sqrt(len(v)),
                loss=(v>1.e-12).mean(),tail=np.quantile(v,.95),worst=v.max())
def main():
    pred={(int(u['d']),u['shape']):u for u in rows('predictions.csv')}
    ref=rows('coby.csv')
    assert len(ref)==720
    pairs=[];cells=[];checks=[];memos=[]
    for d in dims:
        for rad in ([1.,.02] if d==128 else [1.]):
            for o in families(rad):
                with np.load('raw/%d_%s_%s.npz'%(d,rad,o.name)) as f:
                    assert list(f['names'])==names
                    for l,D in zip(f['laws'],f['D']):
                        x=dict(zip(names,D))
                        used={j:[d//2+int(j=="Plus")-int(j=="Match")] for j in x}
                        if d==128:
                            for rank in [18,128]:
                                R=sorted([r for r in ref if r['law']==l and r['shape']==o.name and float(r['radius'])==rad and int(r['rank'])==rank],key=lambda r:int(r['rep']))
                                assert [int(r['rep']) for r in R]==list(range(12))
                                assert all(abs(float(r['origin'])-D[-1,0])<1.e-12 and int(r['calls'])+int(r['unused'])==64 and 0<int(r['calls'])<=64 for r in R)
                                used['C%d'%rank]=[int(r['calls']) for r in R]
                                x['C%d'%rank]=np.array([float(r['gap']) for r in R])
                        fixed=min(names[:4],key=lambda n:x[n].mean())
                        key=dict(d=d,radius=rad,shape=o.name,law=str(l))
                        memo=dict(**key,clipped=int(D[-4].sum()),extrapolated=int(D[-3].sum()),stationary=int(D[-2].sum()),
                                  n=D.shape[1],best=fixed,cal_best=(x['Cal']-x[fixed]).mean(),loss_best=((x['Cal']-x[fixed])>1.e-12).mean())
                        memos.append(memo)
                        for meth,g in x.items():
                            delta=g-D[-1,:len(g)]
                            cells.append(dict(**key,method=meth,n=len(g),allocated=d//2+int(meth=='Plus'),paid_min=min(used[meth]),paid_max=max(used[meth]),paid_mean=float(np.mean(used[meth])),mean=g.mean(),
                                              se=g.std(ddof=1)/np.sqrt(len(g)),start=D[-1,0],change=delta.mean(),regress=(delta>1.e-12).mean(),max_change=delta.max()))
                            if meth=='Cal':continue
                            v=x['Cal'][:len(g)]-g
                            pairs.append(dict(**key,base=meth,**stats(v)))
                            if rad==1. and meth in ('Fixed35','Ray','Match'):
                                pr=float(pred[d,o.name]['vs'+meth])
                                checks.append(dict(**key,base=meth,prediction=pr,eligible=int(abs(pr)>.001),hit=int(pr*v.mean()>0),**stats(v)))
    table('forecast_score.csv',checks);table('pairs.csv',pairs);table('cells.csv',cells);table('diagnosis.csv',memos)
    for l in laws:
        for b in ('Fixed35','Ray','Match'):
            t=[r for r in checks if r['base']==b and r['law']==l and r['eligible']]
            print(l,b,sum(v['hit'] for v in t),'of',len(t),[(v['d'],v['shape'],round(v['mean'],5)) for v in t if not v['hit']])
    for v in memos:
        if v['d']!=128:continue
        def same(r):return all(r[k]==v[k] for k in ['d','radius','shape','law'])
        z={r['method']:r for r in cells if same(r)}
        z1={r['base']:r for r in pairs if same(r)}
        print(v['radius'],v['shape'],v['law'],'Cal',round(z['Cal']['mean'],6),'vs35,Ray,Rev,Four,Plus,C18',*[round(z1[m]['mean'],6) for m in ('Fixed35','Ray','Rev','Four','Plus','C18')],v['best'],round(v['cal_best'],6),'cap/zero',v['clipped'],v['stationary'],'Reg Raw',z['Raw']['regress'])
if __name__=='__main__':main()
