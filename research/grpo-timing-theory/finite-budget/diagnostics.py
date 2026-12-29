from score import *
from model import inner
from scipy.stats import binom,hypergeom
a=read(); t=a[a['target']==1]
c=t[11:43]; flags=c['innerF']-c['innerR']>=.1
print('corner classification',sum(flags & (c['gap']>=.1)),sum(flags & (c['gap']<.1)),sum(~flags & (c['gap']>=.1)))
for z in c[c['gap']<.1]:print(z['name'],np.loadtxt('fresh.in')[z['id'],4:10])
d=np.loadtxt('direct.csv',delimiter=',',skiprows=1)
trial=d[d[:,1]==32];assert np.all(trial[:,0]==np.arange(47))
diff=trial[:,3:]/32-np.c_[t[:47]['full'],t[:47]['reduced']]
print('32 pilot, arm & gap MAEs',abs(diff).mean(),abs(np.diff(diff)).mean())
for i,n,N,f,r in d[d[:,1]==512]:
 z=t[int(i)];assert z['N']==N
 print('direct',i,f/n,r/n, (f-r)/n-z['gap'])
print('sensitivity to lambda, A (holding lambda fixed), C, eta, b, rho, relative errors')
param=np.loadtxt('fresh.in')[0,4:10]
for k in [3,2,4,5,1,0]:
 for delta in [.01,.03,.05]:
    p=[]
    for sign in [-1,1]:
        v=param.copy();v[k]*=1+delta*sign
        f,r=inner(*v,[100000])[:,0]
        p.extend([f,r,f-r])
    print(k,delta,np.round(p,3))
for z in t[[0,53,54,55,56,59,60,66,67,70,71,72,73,77]]:
 print(z['name'],[(v['N'],round(v['gap'],3)) for v in a[a['id']==z['id']] if v['gap']>.015])
v=np.loadtxt(sys.argv[1],delimiter=',',skiprows=1,dtype=int)
for z in t[[0,53,54,55,56,59,60,66,67,70,71,72,73,77]]:
 x=v[v[:,0]==z['id'],2].reshape(2,-1)
 mu=np.minimum(x,z['N']).mean(1)
 print('capped',z['name'],*(round(k,1) for k in mu),round(1-mu[0]/mu[1],4))
print('two-sided Fisher rejection under the indicated pilot rates. equal n; two-sided by symmetry')
def power(n,p,q):
 x=np.arange(n+1);i,j=np.meshgrid(x,x,indexing='ij')
 reject=(i>j)&(2*hypergeom.cdf(np.minimum(i,j),2*n,i+j,n)<=.05+1e-12)
 return binom.pmf(x,n,p)@reject@binom.pmf(x,n,q)
for z in t[[0,53,59,60,70,71]]:
 p,q=z['full'],z['reduced']
 print(z['name'],next(n for n in range(4,161) if power(n,p,q)>=.9),[round(power(n,p,q),4) for n in [20,32,48,64]])
