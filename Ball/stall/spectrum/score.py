from panel import *
anchors=['Window1','Window34']
def stats(x):
    return dict(mean=x.mean(),se=x.std(ddof=1)/np.sqrt(len(x)),
                p95=np.quantile(x,.95),worst=x.max())
def aggregate(tag,method,ncalls,v,m,base,scores,paired):
    gap=tag['gap']
    row={**tag,'method':method,'calls':np.mean(ncalls),'N':len(v)}
    scores.append({**row,**stats(v),'move':np.mean(m>1.e-12),
                'improve':np.mean(v<gap-1.e-12),'regress':np.mean(v>gap+1.e-12),
                'max_excess':v.max()-gap,'save1':np.mean(v<.99*gap),'save3':np.mean(v<.97*gap)})
    for j,x in zip(anchors,base):
        diff=x[:len(v)]-v
        paired.append({**row,'reference':j,**stats(diff),'wins':np.mean(diff< -1.e-12),
                       'losses':np.mean(diff>1.e-12)})
def main():
    controls=list(csv.DictReader(open('coby.csv')))
    assert len(controls)==672
    scores=[];paired=[]; quality=[]
    for d,gap,N,laws in configs():
        for obj in families(d,gap):
            F=np.load(f'raw/{d}_{gap}_{obj.name}.npz')
            names=list(F['names'])
            assert list(F['laws'])==list(laws)
            for i,law in enumerate(laws):
                tag=dict(d=d,gap=gap,shape=obj.name,law=law)
                a=F['gaps'][i]; m=F['moves'][i]
                base=[a[names.index(j)] for j in anchors]
                for j,name in enumerate(names):
                    aggregate(tag,name,F['calls'][j],a[j],m[j],base,scores,paired)
                for j,name in enumerate(['Window34','Window1','Extra','Simplex34','Rank']):
                    q,r,b=F['diag'][i][3*j:3*j+3]
                    quality.append({**tag,'method':name,'slope':q.mean(),'slope_p05':np.quantile(q,.05),
                        'cert_slope':r.mean(),'cert_gain':b.mean(),'cert_active':np.mean(b>1.e-12)})
                if d==128 and gap==D:
                    for rank in [18,128]:
                        records=[r for r in controls if r['shape']==obj.name and r['law']==law and int(r['rank'])==rank]
                        assert len(records)==12
                        assert list(F['frames'][:12])==[r['frame_sha256'] for r in records]
                        def get(f):return np.array([float(r[f]) for r in records])
                        aggregate(tag,'COBYQA'+str(rank),get('calls'),get('gap'),get('norm'),base,scores,paired)
    for k,r in [('scores',scores),('paired',paired),('quality',quality)]:table(k+'.csv',r)
    print(len(scores),'cells',sum(r['N'] for r in scores),'runs',round(sum(r['N']*r['calls'] for r in scores)),'calls')
if __name__=='__main__':main()
