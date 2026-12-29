import sys
import numpy as np
B=np.array([100,300,1000,3000,10000,30000,100000,300000,1000000])
def summary(src,data,out):
 a=np.loadtxt(src,ndmin=2)
 v=np.loadtxt(data,delimiter=',',skiprows=1,dtype=int)
 rows=[];k=0
 for row in a:
    i,seed,n,G,r,b,A,l,C,eta,dF,dM,mode=row
    n=int(n)
    t=v[k:k+2*n].reshape(2,n,5)
    assert np.all(t[:,:,0]==i) and (t[:,:,1]==np.arange(2)[:,None]).all()
    k+=2*n
    for target,label in [(2,'hit'),(3,'confirm')]:
        u=(t[:,:,target,None]<=B).sum(1)
        for N,x,y in zip(B,*u):
            rows.append([int(i),int(n),int(G),r,b,A,l,C,eta,dF,dM,int(mode),label,N,x,y,(x-y)/n])
 assert k==len(v)
 import csv
 with open(out,'w') as f:
    w=csv.writer(f);w.writerow('id n G rho b A lam C eta dF dM mode endpoint N full reduced gap'.split());w.writerows(rows)
if __name__=='__main__':summary(*sys.argv[1:])
