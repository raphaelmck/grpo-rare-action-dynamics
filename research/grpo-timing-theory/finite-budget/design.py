from model import *
from reduce import B
import itertools,csv
p=[]
def add(name,N,n=1024,G=2,r=.03,b=.30,l=1+4/11,C=5,e=.016,F=1.7,M=.3,mode=0):
 assert r!=.01 and C>l*l
 p.append((name,N,n,G,r,b,1,l,C,e,F,M,mode))
add("primary",100000,4096)
for j in [-6,-4,-3,-2,-1,1,2,3,4,6]:
 add("slope%+d"%j,100000,l=1+4/11+j*.03)
for i,(r,b,l,C,e) in enumerate(itertools.product([-1,1],repeat=5)):
 add("corner%02d"%i,100000,512,r=.03*(1+.05*r),b=.30*(1+.05*b),l=1+4/11+.02*l,C=5*(1+.05*C),e=.016*(1+.05*e))
for j in [.25,.5,2,4]:add("step"+str(j),100000,e=.016*j)
for r in [.005,.02,.04]:
 add("original"+str(r),1000000,r=r,b=.25,C=2,l=1+4*r/(1+4*r),e=4*r*r*np.sqrt(8),n=512)
for r,b,C,e,N in [(.005,.06807,4,.006,1000000),(.02,.2,4,.02,100000),(.025,.25,6,.018,30000),(.04,.3,5,.03,3000)]:
 add("balance"+str(r),N,2048,r=r,b=b,C=C,l=1+(C-1)*r/(b+r),e=e)
for G in [2,8]:
 def row(name,N,r,b,l,C,e,M=.3,mode=int(G==8)):
    add(name+str(G),N,1024,G,r,b,l,C,e,M=M,mode=mode)
 row("plain",[243500,74600][G==8],.005,.06807,.5,1,.006)
 row("rare",300000,.005,.06807,1.1,4,.006)
 row("rareShift",300000,.005,.06807,1.05,4,.006)
 row("short",[1900,1330][G==8],.03,.25,.9,4,.015)
 row("mild",[2600,1300][G==8],.03,.2,.7,2,.024)
 row("small",1000,.04,.25,.5,4,[.009,.006][G==8])
 row("fast",100,.04,.25,.5,4,[.09,.06][G==8])
 row("moderate",10000,.02,.15,1.1,4,.006)
 for M in [.1,1.]:
    row("gap"+str(M)+"_",10000,.02,.15,1.1,4,.006,M)
 row("raw",10000,.02,.15,1.1,4,.006,mode=2)
 row("same",100000,.03,.3,1+4/11,5,.016,mode=1)
with open("fresh.in","w") as out,open("key.csv","w") as k:
 print("id,name,N",file=k)
 for i,(name,N,*params) in enumerate(p):
    print(i,893120000+i*10,*params,file=out)
    print(i,name,N,sep=',',file=k)
