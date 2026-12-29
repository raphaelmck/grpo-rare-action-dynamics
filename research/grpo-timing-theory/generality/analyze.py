"""Summaries of the CPU study. No observations from a neural intervention."""
import numpy as np
from scipy.special import beta
from scipy.stats import binom
from scipy.integrate import solve_ivp
rng=np.random.default_rng(4119028)
x=np.genfromtxt('paths.csv',dtype=None,encoding='utf8',delimiter=',',names=True)
assert len(x)==93184 and np.all(x['confirm']>=x['hit'])
def cells(k):
    for j in np.unique(x['cell'][x['kind']==k]):
        yield x[x['cell']==j]
def interval(v,p=.05):
    n=len(v)
    j=int(binom.ppf(p/2,n,.5))
    return np.sort(v)[[j-1,n-j]]
def constant(l):
    a=b=2**.5
    g=1/(1-l)
    return .85/b*(.15*a/b)**(g-1)*beta(1/(1-l),g)/(1-l)
def flow(l,r):
    a=1-.15-r
    def rhs(t,state):
        f,m=np.exp(state)
        f,m=np.array([f,m])/(1+f+m)
        return np.sqrt(2)*np.array([-f*(1-f)+l*m*(1-m),-l*f*(1-f)+m*(1-m)])
    def hit(t,state):
        f,m=np.exp(state)
        return m/(1+f+m)-.1
    hit.terminal=True
    ans=solve_ivp(rhs,[0,1e6],np.log([.15/a,r/a]),events=hit,rtol=1e-10,atol=1e-12)
    return ans.t_events[0][0]/.125
print('Neural design calibration. lambda, rho, median updates, median CI, 10/90%, first median, flow first, asymptotic first, censored at 120k')
ref=[]
for a in cells('Design'):
    r,l=a['rho'][0],a['lambda'][0]
    v=a['confirm']
    ref.append(np.median(v))
    print(l,r,np.median(v),interval(v),np.quantile(v,[.1,.9]),np.median(a['hit']),round(flow(l,r),2),
          round(constant(l)*r**(-1/(1-l))/.125,2),sum(v>120000))
ref=np.reshape(ref,(2,4))
print('between, within, slopes, interaction',ref[1]/ref[0],ref[:,-1]/ref[:,0],
      np.log(ref[:,-1]/ref[:,0])/np.log(8),ref[1,-1]*ref[0,0]/ref[0,-1]/ref[1,0])
a=[row['confirm'] for row in cells('Design')]
n=128
# Four extreme cells only, independent draws. Bootstrap planning from calibration law.
crit=int(binom.ppf(.05/8,n,.5))
lo=[];hi=[]
for j in [0,3,4,7]:
    s=np.sort(rng.choice(a[j],(5000,n)),axis=1)
    lo.append(s[:,crit-1]);hi.append(s[:,n-crit])
low=lo[3]*lo[0]/hi[2]/hi[1]; high=hi[3]*hi[0]/lo[2]/lo[1]
print('n, order bounds, coverage union bound, prob low>1, median bounds',n,crit,n+1-crit,1-8*binom.cdf(crit-1,n,.5),
      np.mean(low>1),np.median(low),np.median(high))
print('log10 slopes last 3, bootstrap 95%, local slopes, flow time medians')
for kind in ['K','Nonlinear','Reinforce']:
    for l in sorted(set(x['lambda'][x['kind']==kind])):
        ar=np.array([v['confirm']*.1 for v in cells(kind) if v['lambda'][0]==l])
        t=np.median(ar,axis=1)
        v=np.log10(t)
        start,end=[np.median(rng.choice(z,(4000,len(z))),axis=1) for z in [ar[-3],ar[-1]]]
        print(kind,l,round((v[-1]-v[-3])/2,5),np.quantile(np.log10(end/start)/2,[.025,.975]).round(5),
              np.diff(v).round(4),t)
print('eta, scaled time 10/50/90%, prediction as eta vanishes',constant(.5))
for a in cells('Fixed'):
    e=a['eta'][0]
    print(e,np.quantile(a['confirm']*e*1.e-10,[.1,.5,.9]))
