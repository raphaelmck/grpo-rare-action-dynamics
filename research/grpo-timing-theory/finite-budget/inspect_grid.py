from model import *
from reduce import B
a=np.genfromtxt('extra.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
for b in a[a['endpoint']=='hit'].reshape(-1,9):
 t=b[0]
 if t['mode']==0 and (t['id']-98)%6 in [2,3]:
  p=inner(*[t[q] for q in 'rho b A lam C eta'.split()],B)
  print(t['id'],t['rho'],t['b'],t['C'],round(t['lam'],3), 'obs/pred at 30k,100k,300k,1M',*[f"{z['full']/256:.2f},{z['reduced']/256:.2f}/{x:.2f},{y:.2f}" for z,x,y in zip(b[-4:],*p[:,-4:])])
