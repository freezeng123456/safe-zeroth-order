"""Clean directional cubature, no random draws and no hidden instance data."""
from calibrate import *
from pathlib import Path
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'crossover'))
from methods import correct,offset
dims=(64,128,256,512,1024)
def table(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
def predict(obj,d):
    g=-obj.grad(np.zeros((1,obj.q)))[0]
    gn=np.linalg.norm(g)
    e=g/gn
    Q=np.linalg.qr(e[:,None],mode='complete')[0][:,1:].T
    u=np.vstack((Q,-Q))*np.sqrt((obj.q-1)/(d-1)) if obj.q>1 else np.zeros((1,1))
    start=-.5*obj.beta*np.sum(obj.star**2)-obj.phi(obj.star)
    k=d//2
    row={'d':d,'shape':obj.name}
    for m,kind in [(k,'full'),(k-1,'cal'),(k-3,'ray')]:
        p=m/d
        step=np.sqrt(2*p*(1-p)/(d+2))
        P=np.array([p-step,p+step])[:,None]
        V=np.sqrt(P)[...,None]*e+np.sqrt(1-P)[...,None]*u
        G=gn*np.sqrt(P)
        def y(t):
            return .5*obj.beta*t*t+obj.phi(V*t[...,None])
        def measure(label,t):row[label]=float(start+y(t).mean())
        if kind=='full':
            for b in (.30,.35,.40):
                measure('Fixed%d'%round(100*b),np.minimum(1.,b*G))
            measure('Norm',np.full_like(G,np.sqrt(p)))
        elif kind=='cal':
            r=np.minimum(1.,G/2)
            t,_,_=calibrate(r,y(r),G,0.,0.)
            measure('Cal',t)
            measure('Match',np.minimum(1.,.35*G))
        else:
            r=np.minimum(1.,.30*G)
            a=offset(d,0.,r)
            measure('Ray',correct(d,0.,r,y(r),y(r+a)))
    for base in ['Fixed35','Ray','Match']:
        row['vs'+base]=row['Cal']-row[base]
    return row
if __name__=='__main__':
    from withheld_line import families
    assert not Path('predictions.csv').exists()
    table('predictions.csv',[predict(obj,d) for d in dims for obj in families(1.)])
