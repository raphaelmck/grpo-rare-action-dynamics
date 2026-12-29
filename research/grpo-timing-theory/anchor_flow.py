"""One-prompt mean-field calculations. Times in integrated SGD step units."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import softmax
from scipy.optimize import brentq
from flow import means, n, mult, R

MAX, COPY = (.06807,.005), (.02314,.00503)
ARMS = dict(A=(.1,1.), B=(.1,.1), C=(.01,1.), D=(0.,1.), O=(.1,None))

def penalty(p,b,rho,k,s,r=1.):
    anchor_f=b if s is None else s*b
    ref=np.array([1-anchor_f-r*rho,anchor_f,r*rho])
    g=k*(ref-p)
    if s is None:
        g[1]=0.
        g-=p*g.sum()
    return g

def flow(b,rho,k,s,r=1.,o=0.,method='LSODA'):
    def prob(z):
        return softmax([0.,z[0],z[1]])
    def rhs(t,z):
        p=prob(z)
        g=(mult*np.prod(p**n,axis=1))@R + penalty(p,b,rho,k,s,r)
        return [2*g[1]+(1+o)*g[2],(1+o)*g[1]+2*g[2],8*p[2]]
    def stop(t,z):
        return prob(z)[2]-.1
    stop.terminal=True
    z0=[*np.log(np.array([b,rho])/(1-b-rho)),0.]
    sol=solve_ivp(rhs,(0,1e19),z0,method=method,events=stop,rtol=2e-10,atol=2e-13,dense_output=True)
    assert sol.status==1,sol.message
    return sol

def constants(b,k,s,r=1.,o=0.):
    """Fixed positive anchor, including deterministic logarithmic correction."""
    B=1+o
    lam=B/2
    D=2-B*lam
    F=brentq(lambda f:f*(k-means(np.array([1-f,f,0.]))[0])-k*s*b,0,b,xtol=1e-19)
    x=np.log(F/(1-F))
    def field(x,w):
        t=np.exp(x)/(1+np.exp(x))
        H=(t/b)**lam*((1-t)/(1-b))**(1-lam)
        m=w*H/(1+w*H)
        f=t*(1-m)
        negalpha,beta=means(np.array([1-f-m,f,m]))
        L=H*(beta-k)/(1+w*H)
        return 2*(b*k*s+f*(negalpha-k))+B*w*L,L
    _,L=field(x,0.)
    eps=1e-22j
    px,lx=np.imag(field(x+eps,0.))/eps.imag
    pw,lw=np.imag(field(x,eps))/eps.imag
    xi=-pw/px
    correction=-(lw+lx*xi)/(D*L**2)
    return F,L,np.log1p(k*r/L)/(D*k*r),correction

def critical(b,K,delta,o=0.):
    """Scaled crossing time by the joint critical ODE with V as variable."""
    B=1+o
    gam=2/(2-B)
    al,be=means(np.array([1.,0.,0.]))*[-1,1]
    def rhs(v,z):
        S=max(0,z[0])
        J=(1-b)*S**(gam-1)*np.exp(-2*v)
        return [(2-B)*b*(al*np.exp(-(2-B)*v)-K*S*J)/(be+delta*J),J/(be+delta*J)]
    sol=solve_ivp(rhs,[0,40],[0.,0.],rtol=1e-11,atol=1e-15,method='DOP853')
    assert sol.success
    return sol.y[1,-1]

def print_row(*xs):
    print(' '.join(f'{x:.9g}' if isinstance(x,(float,np.floating)) else str(x) for x in xs))

if __name__=='__main__':
    print('Fixed-anchor limits: arm b F l rhoT log-coefficient')
    for b,_ in (MAX,COPY):
        for name in 'ABC':
            print_row(name,b,*constants(b,*ARMS[name]))
    print('Finite rarity: rho A B C D O times')
    for rho in (.05,.03,.02,.01,.005,.0025,.001,.0001,.00001):
        print_row(rho,*(flow(MAX[0],rho,*p).t[-1] for p in ARMS.values()))
    print('Task proxy: b rho overlap arm T, then (time, exposure, y) before T')
    for o in (0.,.5):
        for b,rho in (MAX,(COPY[0],MAX[1]),COPY):
            for name in 'AOD':
                sol=flow(b,rho,*ARMS[name],o=o)
                print_row(b,rho,o,name,sol.t[-1],*[i for t in (5,20,40,60,100,120) if t<sol.t[-1]
                                                   for i in [t,sol.sol(t)[2],sol.sol(t)[1]]])
    print('Fixed anchor remainder: arm rho T-T0 T-T0-logterm')
    for name in 'ABC':
        _,_,lead,corr=constants(MAX[0],*ARMS[name])
        for rho in (.005, .001, .0001,1e-5,1e-6,1e-7):
            T=flow(MAX[0],rho,*ARMS[name]).t[-1]
            print_row(name,rho,T-lead/rho,T-lead/rho-corr*np.log(1/rho))
    print('Critical window: overlap K delta limit, scaled/limit at decreasing rho')
    for o in (0.,.25):
        for K,delta in ((0,0),(1000,0),(1000,50),(0,50)):
            gam=2/(1-o)
            I=critical(MAX[0],K,delta,o)
            vals=[]
            for rho in (1e-3,1e-4,1e-5,1e-6):
                k=max(K*rho**gam,delta*rho**(gam-1))
                s=K*rho**gam/k if k else 1.
                vals.append(flow(MAX[0],rho,k,s,o=o).t[-1]*rho**gam/I)
            print_row(o,K,delta,I,*vals)
    print('Direct regime: s rho Dd rho T / log(d/(w+d rho)^lambda)')
    for power in (.5,1.,2.):
        for rho in (1e-4,1e-6,1e-8,1e-10):
            s=rho**power
            T=flow(MAX[0],rho,.1,s).t[-1]
            print_row(s,rho,1.5*.1*rho*T/np.log(.1/np.sqrt(.1*s+.1*rho)))

def joint(z,k,s=1.,o=0.):
    """b/rho=z, rho tends to zero. Use V as independent variable."""
    al,be=means(np.array([1.,0.,0.]))*[-1,1]
    B=1+o
    def fun(v,Y):
        U,T=Y
        F=np.exp(B*v-2*U)
        den=(be-k)*np.exp(2*v-B*U)+k
        return [z*(al*F+(0 if s is None else k*(F-s)))/den,1/den]
    sol=solve_ivp(fun,(0,80),[0,0],method='DOP853',rtol=1e-11,atol=1e-14)
    assert sol.success
    return sol.y[1,-1]

if __name__=='__main__':
    print('Joint limit: overlap b/rho full omit zero, omit-full, initial curvature of y gap')
    for o in (0.,.5):
        for b,rho in [MAX,(COPY[0],MAX[1]),COPY,(.005,.005),(.001,.005)]:
            times=[joint(b/rho,*ARMS[name],o=o) for name in 'AOD']
            p=np.array([1-b-rho,b,rho])
            G=(mult*np.prod(p**n,axis=1))@R
            dx,dy=np.array([[2,1+o],[1+o,2]])@G[1:]
            df=b*((1-b)*dx-rho*dy)
            print_row(o,b/rho,*times,times[1]-times[0],-.1*df*((1+o)*(1-b)-2*rho))
