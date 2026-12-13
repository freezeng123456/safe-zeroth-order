"""Post-study mechanism check. No policy changes and no new random frames."""
from study import *
F=frames(N)
E,W=F[:,:64,0],F[:,:64,1]
rows=[]
for name,near,g,p in cases():
    y=.405+g(.9*E[:,:63],.9*W[:,:63])
    c=(.405-y)/1.35
    T=np.linalg.norm(c,axis=1)
    a=c/T[:,None]
    et,wt=(np.einsum('ij,ij->i',a,U[:,:63]) for U in (E,W))
    z,h=E[:,63],W[:,63]
    proj=.96*et+.16*z
    d=.96*np.minimum(.95,T)
    def slope(t):return 1.5*t-1.5*(np.maximum(0.,t-.233)**2-np.maximum(0.,t-.233-1/6)**2)
    def other(t):return 1.5*t-1.5*np.maximum(0.,t-.541)**2
    last=g(proj,.96*wt+.16*h)
    w=(-last-slope(d))/np.maximum(.04,other(d)-slope(d))
    s,b=mixed(T,.4736+last)
    # Compare with the local directional derivative on the unshifted action.
    def fun(b):return .5*(s*s+b*b)+g(s*et+b*z,s*wt+b*h)
    dr=(fun(1e-5)-fun(-1e-5))/2.e-5
    benefit=b*dr
    diff=fun(b)-fun(0.)
    rows.append(dict(case=name,meanT=T.mean(),meanW=w.mean(),below=(w<=-.5).mean(),above=(w>=1.5).mean(),
        meanB=b.mean(),rmsB=np.sqrt(np.mean(b*b)),linear=benefit.mean(),curvature=(diff-benefit).mean(),diff=diff.mean(),
        align=np.mean(-b*dr)/(np.mean(b*b)*np.mean(dr*dr))**.5))
write('diagnosis.csv',rows)
for row in rows:
    if 'near' not in row['case']:print(row['case'],*[round(float(v),6) for v in list(row.values())[1:]])

