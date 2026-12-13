from models import *
from scipy.special import betaincc
def scalar(d,gap,obj):
    r=d//2-3
    a,b=r/2,(d-r)/2
    threshold=3*.02/np.sqrt(d)/(obj.beta*gap)
    p=betaincc(a,b,min(1.,threshold))
    # E[1_{p>threshold} p^j] for j=0,1/2,1
    from scipy.special import betaln
    def moment(j):return np.exp(betaln(a+j,b)-betaln(a,b))*betaincc(a+j,b,min(1.,threshold))
    u=moment(1);v=np.sqrt(threshold)*moment(.5)
    decrease=gap*(2*obj.beta*(u-v)/2.55-obj.beta**2*(u-2*v+threshold*p)/2.55**2)
    return dict(d=d,gap=gap,name=obj.name,threshold=threshold,move=p,decrease=decrease)
if __name__=='__main__':
    assert not Path('prediction.csv').exists()
    table('prediction.csv',[scalar(d,gap,obj) for d in dims for gap in ([D,D/4,D*4] if d==128 else [D]) for obj in iso(gap)])
