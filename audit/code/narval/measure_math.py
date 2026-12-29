"""Count-space inputs and FP64 optimizer contrasts. Ascent convention throughout."""
import math
import numpy as np
import torch

N = np.array([(8-f-m,f,m) for f in range(9) for m in range(9-f)])
MULT = np.array([math.comb(8,f)*math.comb(8-f,m) for _,f,m in N])
IND = {tuple(n):i for i,n in enumerate(N)}
R = np.array([0.,-1.7,.3])
D = R-(N@R/8)[:,None]
ADV = D/(np.sqrt((N*D**2).sum(1,keepdims=True)/7)+.0001)
ADV[N.max(1)==8]=0
REW = N*ADV/8
MIX = (N[:,2]>0)&(N[:,2]<8)
FIXED = [IND[7,0,1],IND[6,1,1]]
REPLACED = np.array([IND[h+m,f,0] for h,f,m in N])
KEYS = [f"{panel}_{s}" for panel in ("local","train","eval") for s in ("x","y","m")]


def counts(p,ref):
    p,ref = np.asarray(p,dtype=float),np.asarray(ref,dtype=float)
    w=MULT*(p**N).prod(1)
    assert abs(w.sum()-1)<1e-12 and p.min()>0 and ref.min()>0
    d=N/8*.1*(ref/p-1)
    k=d-p*d.sum(1,keepdims=True)
    assert np.max(abs(w@k-.1*(ref-p)))<1e-12
    return w,k[:,1:]


def select(w,block,t):
    # Exact non-mixed stratum and two dominant mixed counts. Four IID tail draws.
    tail=MIX.copy()
    tail[FIXED]=False
    mass=w[tail].sum()
    idx=np.where(~tail)[0].tolist()
    draws=[]
    if mass:
        rng=np.random.default_rng([260122,block,t])
        draws=rng.choice(np.where(tail)[0],size=4,replace=True,p=w[tail]/mass).tolist()
    weights={i:float(w[i]) for i in idx}
    for i in draws:
        weights[i]=weights.get(i,0.)+float(mass)/4
    assert abs(sum(weights.values())-1)<1.e-12
    return weights,draws,float(mass)


def stats(p,q):
    w,k=counts(p,q)
    rf,rm=w@REW[:,1:]
    kf,km=w@k
    return dict(draws=8*p[2],mixed=w[MIX].sum(),single=w[FIXED[0]],
                both=w[(N[:,1]>0)&(N[:,2]>0)].sum(),multi=w[N[:,2]>1].sum(),
                rM=rm,rF=rf,kM=km,kF=kf,gM=rm+km,gF=rf+kf,per_draw=rm/(8*p[2]))


class Shadow:
    def __init__(self,t,old_first,old_second,L):
        self.L=L.double()
        self.h=-.9*old_first.double()/(1-.9**t)
        self.q=.1/(1-.9**t)
        self.v=.999*old_second.double()/(1-.999**t)
        self.c=.001/(1-.999**t)
        self.P=self.recip(0.)
        self.lr=1e-5
        assert self.v.min()>=0 and torch.isfinite(self.L).all()

    def recip(self,g):
        return 1./(torch.sqrt(self.v+self.c*g*g)+1e-8)

    def step(self,g):
        g=g.double()
        return self.lr*self.recip(g)*(self.h+self.q*g)

    def split(self,g1,g0):
        x,y=g1.double(),g0.double()
        p,r=self.recip(x),self.recip(y)
        terms = [self.q*self.P*(x-y),self.q*((p+r)/2-self.P)*(x-y),
                 self.q*(p-r)*((x+y)/2),(p-r)*self.h]
        direct=self.L@(self.step(x)-self.step(y))
        vals=torch.stack([self.L@(self.lr*z) for z in terms])
        err=(direct-vals.sum(0)).abs()/vals.abs().sum(0).clamp_min(1)
        assert err.max()<=1e-10,err.max()
        return vals,direct,err.max()

    def geometry(self,ab):
        a,b=ab.double()
        out={}
        for key,p in (("raw",1.),("fixed",self.P)):
            aa=a@(p*a)
            lam=(a@(p*b))/aa if aa>0 else torch.zeros_like(aa)
            e=b-lam*a
            out[key]=dict(aa=aa.item(),ab=(a@(p*b)).item(),bb=(b@(p*b)).item(),
                          lam=lam.item(),ee=(e@(p*e)).item(),la=(self.L@(p*a)).tolist(),
                          lb=(self.L@(p*b)).tolist(),le=(self.L@(p*e)).tolist())
        return out

    def natural(self,ab,k):
        # Same two source gradients, exact first-order sum under reconstructed inputs.
        ab=ab.double()
        coefs=np.stack([k+REW[:,1:],k+REW[:,1:]*[1,0],k,k+REW[:,1:]*[0,1]])
        z=torch.as_tensor(coefs.reshape(-1,2),device=ab.device,dtype=torch.float64)
        vals=[]
        for chunk in z.split(4):
            g=chunk@ab
            vals.append(self.step(g)@self.L.T)
        return torch.cat(vals).reshape(4,len(N),-1).cpu().numpy()
