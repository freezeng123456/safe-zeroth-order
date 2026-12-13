"""Read only precomputed raw gaps for the locked sign test and paired tables."""
from predict import *
from eval_rules import names,laws
from withheld import families
def readrows(path):
    with open(path) as f:return list(csv.DictReader(f))
def raw(d,rad,o):
    with np.load('raw/%d_%s_%s.npz'%(d,rad,o)) as f:
        assert (f['names']==names).all()
        return f['D']
def summary(v):
    return dict(n=len(v),mean=v.mean(),pairedSE=v.std(ddof=1)/np.sqrt(len(v)),loss=(v>1e-12).mean(),
                tail=np.quantile(v,.95),worst=v.max())
def check():
    signs=[]
    for row in readrows('shapes.csv'):
        d=int(row['d']);o=row['shape']
        D=raw(d,1.,o)
        for base in ('full','frozen','still'):
            pr=float(row[base])
            for law,B in zip(laws,D):
                v=B[names.index("Rev")]-B[names.index(base.title())]
                s=summary(v)
                signs.append(dict(d=d,name=o,base=base,law=law,prediction=pr,
                  hit=int(pr*v.mean()>0),eligible=int(abs(pr)>.001),**s))
    table('forecast_score.csv',signs)
    for law in laws:
        for base in ('full','frozen','still'):
            T=[r for r in signs if r['base']==base and r['law']==law and r['eligible']]
            print(law,base,sum(r['hit'] for r in T),len(T),[(r['d'],r['name'],round(r['mean'],5)) for r in T if not r['hit']])
def paired128():
    R=readrows('coby.csv')
    rows=[];methods=names+['C18','C128']
    for rad in [1.,.02]:
        for obj in families(rad):
            o=obj.name
            for law,B in zip(laws,raw(128,rad,o)):
                x=dict(zip(names,B))
                for rank in (18,128):
                    d=[u for u in R if int(u['rank'])==rank and u['law']==law and u['shape']==o and float(u['radius'])==rad]
                    d.sort(key=lambda u:int(u['rep']))
                    assert [int(u['rep']) for u in d]==list(range(12))
                    assert all(int(u['calls'])==64 and abs(float(u['origin'])-B[-1,0])<1.e-12 for u in d)
                    x['C%d'%rank]=np.array([float(u['gap']) for u in d])
                x['start']=B[-1]
                for method in methods:
                    if method=='OrthGuard' and (rad==1 or law=='exact'):continue
                    for base in ['start','Full','Long','Frozen','Match','Still','Rev','Four','Guard','C18','C128']:
                        if method==base:continue
                        n=min(len(x[method]),len(x[base]))
                        v=x[method][:n]-x[base][:n]
                        rows.append(dict(radius=rad,name=o,law=law,method=method,base=base,**summary(v)))
                print(rad,o,law,'gaps',*[round(x[j].mean(),7) for j in ['start','Full','Long','Match','Still','Frozen','Rev','Four','ZeroGuard','Guard','C18','C128']])
                print('   Rev−Full SE, loss, tail, max',*[round(v,6) for v in list(summary(x['Rev']-x['Full']).values())[1:]],
                      'accept, fallback',int(B[-4].sum()),int(B[-3].sum()),'regress Full Rev Four Guard',*[int((x[j]>B[-1]+1e-12).sum()) for j in ['Full','Rev','Four','Guard']])
    table('d128_pairs.csv',rows)
    for rad in [1.,.02]:
        for law in laws:
            for meth in ('Rev','Guard'):
                print(rad,law,meth,'paired means per shape against C18/128',*[round(r['mean'],6) for r in rows if r['radius']==rad and r['law']==law and r['method']==meth and r['base'].startswith("C")])
if __name__=='__main__':check();paired128()
