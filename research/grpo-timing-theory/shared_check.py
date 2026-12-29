"""Independent clock, two-prompt limit, and matched AdamW step checks."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from flow import means
from anchor_flow import joint,MAX,COPY

alpha,beta=means(np.array([1.,0.,0.]))*[-1,1]
k=.1
zm=MAX[0]/MAX[1]
zc=COPY[0]/COPY[1]

def scalar(z,s=1.,c=1.,end=55.,j0=0.):
    # Symmetric 2-prompt limit. V is integrated (weighted) miss reinforcement.
    C=.5+1.5*(1+c)/2
    a,L=(alpha,0.) if s is None else (alpha+k,k*s)
    def rhs(j,Y):
        u,t,uz,us,tz,ts=Y
        F=np.exp(-2*u+j)
        h=(beta-k)*np.exp(-u+C*j)+k
        q=(h-k)/h
        g=z*(a*F-L)/h
        gu=-2*z*a*F/h+g*q
        return g,1/h,gu*uz+g/z,gu*us-(0 if s is None else z*k/h),q*uz/h,q*us/h
    sol=solve_ivp(rhs,(0,end),np.zeros(6),method="DOP853",rtol=3e-11,atol=1e-13,dense_output=True)
    assert sol.success
    return sol

def two(z=(zm,zc),r=(1.,1.),s=(1.,1.),c=.5,end=95.,omit=False):
    z,r,s=map(np.asarray,(z,r,s))
    K=1.5*np.array([[1.,c],[c,1.]])
    def rhs(j,Y):
        x=Y[0]
        h=.5*r*((beta-k)*np.exp(.5*x+K@Y[1:3])+k)
        u=z*(alpha*np.exp(x)+(0 if omit else k*(np.exp(x)-s)))
        return np.array([h.sum()-2*u.mean(),*h,1.])/h.sum()
    sol=solve_ivp(rhs,(0,end),np.zeros(4),method="DOP853",atol=2e-13,rtol=4e-11,dense_output=True)
    assert sol.success
    return sol

def at_time(sol,t,idx):
    return brentq(lambda j:sol.sol(j)[idx]-t,0,sol.t[-1],xtol=1e-13)

def clocks():
    print('z s T zTz/T -sTs/T exposure_at_scaled_time_.1')
    for z in (.2,zc,zm,60.):
        for s in (.1,.5,1.,None):
            sol=scalar(z,s)
            u,T,uz,us,tz,ts=sol.y[:,-1]
            expo=8*(at_time(sol,.1,1)-k*.1)/(beta-k)
            print(f'{z:.6f} {s} {T:.8f} {z*tz/T:.7f} {-(s or 0)*ts/T:.7f} {expo:.8f}')
            assert 0<z*tz/T<1 and 0<=-(s or 0)*ts/T<.5
            np.testing.assert_allclose(T,joint(z,k,s),rtol=2e-8)
            e=1e-5
            fdz=(scalar(z*(1+e),s).y[1,-1]-scalar(z*(1-e),s).y[1,-1])/(2*e*z)
            np.testing.assert_allclose(tz,fdz,rtol=3e-6)
            if s is not None:
                fds=(scalar(z,s+e).y[1,-1]-scalar(z,s-e).y[1,-1])/(2*e)
                np.testing.assert_allclose(ts,fds,rtol=3e-6)
    print('c T_max T_copy T_copy_omit')
    for c in (1,.75,.5,.25,0):
        vals=[scalar(z,s,c).y[1,-1] for z,s in [(zm,1.),(zc,1.),(zc,None)]]
        print(c,*map(float,vals))
        for z,s,T in zip([zm,zc,zc],[1.,1.,None],vals):
            np.testing.assert_allclose(two((z,z),c=c,omit=s is None).y[3,-1],T,rtol=2e-9)
    for cm in (1.,.75,.5):
        target=scalar(zm,c=cm).y[1,-1]*COPY[1]/MAX[1]
        root=brentq(lambda c:scalar(zc,c=c).y[1,-1]-target,0.,1.)
        print('copy c giving equal integrated times at actual rho, max c',cm,root)
    print('heterogeneous: c scales T integrated_exposure_at_.2')
    for c in (0.,.5,1.):
        for s in ((.1,.1),(1.,.1),(1.,1.)):
            sol=two(s=s,c=c,r=(1.3,.7))
            print(c,s,float(sol.y[3,-1]),8*(at_time(sol,.2,3)-.2*k)/(beta-k))
    # Check that the different clock parameterizations have the correct sign.
    for c in (0.,.5,1.):
        s1=two(s=(.1,.1),c=c)
        s2=two(s=(1.,.1),c=c)
        assert s1.y[3,-1]>s2.y[3,-1]
        for t in np.linspace(.01,.98*s2.y[3,-1],15):
            j1,j2=[at_time(sol,t,3) for sol in (s1,s2)]
            assert j2>j1 and np.all(s2.sol(j2)[:3]>s1.sol(j1)[:3])

def adam():
    rng=np.random.default_rng(48135)
    worst=0.
    for t in (1,2,200,600):
        for rep in range(25):
            x=rng.normal(size=35)
            # Nonlinear panel and an affine term.
            mat=rng.normal(size=(9,35))*.3
            a=rng.normal(size=35)
            panel=lambda y: a@y+np.sin(mat@y).mean()
            J=a+np.cos(mat@x)@mat/len(mat)
            m,v=np.zeros_like(x),np.zeros_like(x)
            for i in range(1,t):
                g=rng.normal(size=x.size)*(.01 if i%3 else 1.)
                m=.9*m+.1*g
                v=.999*v+.001*g*g
            g0,g1=rng.normal(size=(2,len(x)))
            eps,eta,decay=1e-8,1e-3,.01
            b1,b2=.9,.999
            d=1-b1**t
            h=b1*m/d
            scale=(1-b1)/d
            def P(g):
                return 1/(np.sqrt((b2*v+(1-b2)*g*g)/(1-b2**t))+eps)
            # two independent forwards with the explicit AdamW recurrence
            def forward(g):
                mnew=b1*m+(1-b1)*g
                vnew=b2*v+(1-b2)*g*g
                step=eta*(mnew/d/(np.sqrt(vnew/(1-b2**t))+eps)-decay*x)
                return panel(x+step),step
            f0,d0=forward(g0)
            f1,d1=forward(g1)
            bars=(g0+g1)/2
            p0,p1=P(g0),P(g1)
            # Include the first step, where adding and subtracting P(0)
            # in float64 can lose several significant digits.
            base=P(np.zeros_like(x))
            proj=lambda y: eta*(J@y)
            geom=proj(scale*base*(g1-g0))
            adapt=proj(scale*((p1+p0)/2-base)*(g1-g0))+proj(scale*(p1-p0)*bars)
            memory=proj((p1-p0)*h)
            rem=(f1-panel(x)-J@d1)-(f0-panel(x)-J@d0)
            err=abs(geom+adapt+memory+rem-(f1-f0))
            worst=max(worst,err)
            np.testing.assert_allclose(geom+adapt+memory+rem,f1-f0,atol=3e-9,rtol=0)
            # Coupled curvature bound, using a global spectral Hessian bound.
            L=np.linalg.norm(mat,2)**2/len(mat)
            assert abs(rem)<=L*np.linalg.norm(d1-d0)*max(np.linalg.norm(d1),np.linalg.norm(d0))+1e-13
    print('100 nonlinear matched AdamW identities, worst absolute error',worst)
    # A single previous score 1. Same state, new gradients 2 and 3.
    step=lambda g:(.09+.1*g)/(1-.9**2)/(np.sqrt((.000999+.001*g*g)/(1-.999**2))+1e-8)
    print('increasing raw gradient, decreasing step',step(2),step(3))
    assert step(3)<step(2)

def balanced():
    """Same weighted F anchor, common state, exact expectation over 90 inputs."""
    from flow import n,R,mult
    x=np.array([1.,0.,0.])
    y=np.array([[.5,1.,0.],[.5,0.,1.]])
    p=np.array([[.975,.02,.005],[.991,.006,.003]])
    b=np.array([.06,.024])
    r=np.array([.005,.005])
    s0,s1=np.array([.5,.5]),np.array([.65,.125])
    assert abs(b@(s1-s0))<1e-16
    eta=.01
    m=np.array([.015,-.01,.02])
    v=np.array([.00015,.001,.002])
    h=.9*m/(1-.9**200)
    q=.1/(1-.9**200)
    P=lambda g:1/(np.sqrt((.999*v+.001*g*g)/(1-.999**200))+1e-8)
    avg=np.zeros((3,3))
    for i in range(2):
        prob=mult*np.prod(p[i]**n,axis=1)
        def grad(s):
            ref=np.array([1-s[i]*b[i]-r[i],s[i]*b[i],r[i]])
            weights=.1*(ref/p[i]-1)*n/8
            g=R+weights-weights.sum(axis=1,keepdims=True)*p[i]
            return g[:,1,None]*x+g[:,2,None]*y[i]
        g0,g1=grad(s0),grad(s1)
        avg[0]+=.5*prob@(g1-g0)
        avg[1]+=.5*prob@(eta*q*P(0.)*(g1-g0))
        avg[2]+=.5*prob@(eta*(P(g1)*(h+q*g1)-P(g0)*(h+q*g0)))
    print("balanced redistribution, norms of expected raw, frozen, Adam contrasts",
          *map(float,np.linalg.norm(avg,axis=1)))
    assert np.linalg.norm(avg[:2])<1e-14 and np.linalg.norm(avg[2])>1e-10

if __name__=='__main__':
    clocks()
    adam()
    balanced()
