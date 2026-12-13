from predict import *
from withheld import families
assert not Path('shapes.csv').exists()
table("shapes.csv",[predict(d,obj) for d in dims for obj in families()])
print("shape rev128 vsFull128 vsFrozen128")
for obj in families():
    r=predict(128,obj)
    print(obj.name,*[round(r[k],7) for k in ['revision','full','frozen']])
