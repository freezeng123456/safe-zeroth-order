from design import *
for g in (.09,.12,.07):
    score,u=design(g=g,n=28,nz=28,nq=25,nd=3,iters=45)
    np.savetxt('test_%d.tsv'%round(g*1000),np.round(u*1000).astype(int).reshape(6,-1),fmt='%d',delimiter='\t')
    print(g,np.round(score[::3],3),flush=True)
    true=design(g=g,init=np.round(u,3),fit=False,n=56,nz=60,nq=41,nd=9)[0]
    print(round(true.max(),4),np.round(true[::4],3),flush=True)
