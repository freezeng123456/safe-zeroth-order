from pathlib import Path
import csv
import numpy as np
D=.00648
dims=[128,64,256,512]
def table(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
class Iso:
    def __init__(self,gap,K):
        self.name={1.:'iso1',2.5:'iso25',4.:'iso4'}[K]
        self.beta=K
        self.q=1
        self.star=np.array([np.sqrt(2*gap/K)])
    def phi(self,w):return -self.beta*w[...,0]*self.star[0]
    def grad(self,w):return np.zeros_like(w)-self.beta*self.star
def iso(gap):return [Iso(gap,K) for K in (1.,2.5,4.)]
def families(gap):
    import withheld
    return iso(gap)+withheld.families(gap)
