"""Exactly integrate all-H groups at the first update over the train distribution."""
import numpy as np
from head import data
from tree import softmax,leaves,refs,aggregate
from train import sample,gradient
from decomposition import parts
from summarize import save
x,z,r,n,end=data('ar')
p=softmax(z)
q=refs(p[:n],r[:n],3)['P']
h=aggregate(leaves(p[:n],3),r[:n])[:,0]
rows=[]
ix=np.arange(n)
correct=np.argmin(r[:n],axis=1)
tokens=np.stack([correct//100,correct//10%10,correct%10],1)
nodes=np.stack([np.zeros(n,dtype=int),1+tokens[:,0],11+correct//10],1)
qsel=q[ix[:,None],nodes,tokens]
states=x[ix[:,None],nodes]
prob=p[ix[:,None],nodes]
g,_=gradient(states[:,None],prob[:,None],tokens[:,None],qsel[:,None],np.zeros((n,1)),np.full(n,.1))
for scale in (0.,.1,.25,.5,1.):
    w=.003*scale*g/(np.abs(g)+1e-8)
    d=[]
    for i in range(n,end):
        zt=z[i]+x[i]@w
        diff=aggregate(leaves(softmax(zt),3),r[i])-aggregate(leaves(p[i],3),r[i])
        d.append(np.column_stack([parts(z[i],r[i],zt),100*diff[:,2]]))
    val=-np.average(np.mean(d,0),weights=h**8,axis=0)
    rows.append(dict(scale=scale,prob=(h**8).mean(),fixed=val[0],mix=val[1],MH=val[2],M_pp=val[3]))
save('all-H.csv',rows)
