"""CPU checks for SWITCH.md. Run from here with ../../.venv/bin/python -B switch_check.py."""
import csv
from pathlib import Path
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from flow import R, mult, n, means, run as direct_flow

k=.1
a,beta=means(np.array([1.,0.,0.]))
a=k-a
g=beta-k
s={'A':1.,'B':.1}
rho=.005
A,B,C=2.,1.,2.
lam=B/A
D=C-B*lam

def fixed(b,l=lam):
    def coeff(i):
        f=brentq(lambda f:f*(k-means(np.array([1-f,f,0.]))[0])-k*b*s[i],0,b,xtol=1.e-16)
        H=(f/b)**l*((1-f)/(1-b))**(1-l)
        return f,H*(means(np.array([1-f,f,0.]))[1]-k)
    return [coeff(i) for i in 'AB']

def fixedtime(L,plan):
    y=1.
    t=0.
    for end,arm in plan:
        rate=L[arm]
        rem=math.log1p(k*y/rate)/(D*k)
        if t+rem<=end: return t+rem
        y=y*math.exp(-D*k*(end-t))+rate/k*math.expm1(-D*k*(end-t))
        t=end
    raise AssertionError('missing continuation')

def integrate(z,plan,finite=False,tol=2e-10,stages=False):
    # Independent variable j, state (log odds shift X, scaled time theta).
    # In the finite model j is accumulated mean miss input in flow time.
    b=z*rho
    def prob(x,j):
        f=b*np.exp(x)
        m=rho*np.exp(lam*x+D*j)
        return np.array([1-b-rho,f,m])/(1-b-rho+f+m)
    def hit(j,u): return prob(u[0],j)[2]-.1
    def boundary(j,u): return u[1]-end
    hit.terminal=boundary.terminal=True
    j=0.
    u=np.zeros(2)
    trace=[]
    for end,arm in plan:
        def rhs(j,u):
            x=u[0]
            if finite:
                p=prob(x,j)
                rf,rm=((mult*np.prod(p**n,axis=1))@R)[1:]
                v=(rm+k*(rho-p[2]))/rho
                base=(rf-k*p[1])/rho
            else:
                v=g*np.exp(lam*x+D*j)+k
                base=-z*a*np.exp(x)
            return [B+A*(base+k*z*s[arm])/v,1/v]
        events=([hit] if finite else [])+([boundary] if np.isfinite(end) else [])
        sol=solve_ivp(rhs,(j,25),u,method='LSODA' if z>100 else 'DOP853',
                      events=events,atol=tol*.05,rtol=tol)
        assert sol.success
        j=sol.t[-1]
        u=sol.y[:,-1]
        trace.append((u[0],j,u[1]))
        if (finite and len(sol.t_events[0])) or j>=25:
            assert not finite or abs(hit(j,u))<1e-8
            return trace if stages else u[1]
    raise AssertionError('missing continuation')

def plan(name,c):
    if name[0]==name[1] or c==0: return [(np.inf,name[1])]
    return [(c,name[0]),(np.inf,name[1])]

def compare(fn):
    ta,tb=[fn(plan(i,0.)) for i in ['AA','BB']]
    def diff(c): return fn(plan('AB',c))-fn(plan('BA',c))
    star=brentq(diff,0.,ta,xtol=1e-10)
    assert 0<star<ta<tb
    floor=brentq(lambda c:fn(plan('AB',c))-4*c,0.,ta,xtol=1e-10)
    print('  c0/TA, c*/TA for strict capped forecast at L=4c:',floor/ta,star/ta)
    if floor<star:
        c=(floor+star)/2
        capped=[min(fn(plan(i,c)),4*c) for i in ['AA','BA','AB','BB']]
        assert min(np.diff(capped))>0
    row=[fn(plan(i,ta/4)) for i in ['AA','BA','AB','BB']]
    assert ta<min(row[1:3])<=max(row[1:3])<tb
    print('  AA BA AB BB at c=TA/4, interaction, c*, c*/TA:',*(f'{v:.8f}' for v in
          [*row,row[0]+row[3]-row[1]-row[2],star,star/ta]))
    return star

def pulses(fn,u):
    early=fn([(u,'A'),(2*u,'B'),(np.inf,'B')])
    late=fn([(u,'B'),(2*u,'A'),(np.inf,'B')])
    assert min(early,late)>2*u
    return early-late

def study():
    for z in [13.614,4.6004]:
        print('z',z,'b',z*rho)
        (fa,la),(fb,lb)=fixed(z*rho)
        print('fixed b F_A l_A F_B l_B',fa,la,fb,lb)
        assert la>lb
        L=dict(A=la,B=lb)
        fx=lambda p:fixedtime(L,p)
        star=compare(fx)
        assert abs(star-math.log1p(k/(la+lb))/(D*k))<1e-8
        print('equal .05 pulses fixed b, early minus late',pulses(fx,.05))
        for finite in [False,True]:
            print('finite first hit' if finite else 'joint rarity')
            fn=lambda p:integrate(z,p,finite)
            compare(fn)
            if finite:
                for arm in s:
                    direct=rho*direct_flow(z*rho,rho,k,anchor=s[arm]*z*rho)[0]
                    assert abs(fn(plan(arm*2,0))-direct)<2e-8
            print('equal .05 pulses early minus late',pulses(fn,.05))
            for name in ['AA','AB','BA','BB']:
                spec=plan(name,.18)
                assert abs(fn(spec)-integrate(z,spec,finite,2e-12))<2e-8
    b=.06807
    weak=[(f,(f/b)**.003*((1-f)/(1-b))**.997,q) for f,q in fixed(b,.003)]
    print('weak alignment, fixed b (F,H,l) at b=.06807 and lambda=.003',weak)
    assert weak[0][1]>weak[1][1] and weak[0][2]<weak[1][2]
    # At small c, more early exposure and a later crossing after a common B tail.
    d=(2-2*.003**2)*k
    def early(row,c=.01):
        f,H,q=row
        y=(1+q/k)*np.exp(-d*c)-q/k
        return (8*H*k/q*(-np.log(y)/d-c), c+np.log1p(k*y/weak[1][2])/d)
    e1,e2=map(early,weak)
    print('early exposure, then B time',e1,e2)
    assert e1[0]>e2[0] and e1[1]>e2[1]
    print('equal pulses in joint limit: z, X and j differences at .10, time diff')
    for z in [.02,.2,4.6004,13.614,60.,1000.,1e5]:
        p1=[(.05,'A'),(.10,'B'),(np.inf,'B')]
        p2=[(.05,'B'),(.10,'A'),(np.inf,'B')]
        first,second=[integrate(z,p,stages=True) for p in (p1,p2)]
        dx,dj,_=np.subtract(first[1],second[1])
        gap=pulses(lambda p:integrate(z,p),.05)
        print(z,dx,dj,gap)
        assert abs(gap-pulses(lambda p:integrate(z,p,tol=2e-12),.05))<2e-8
        if z==.02: assert min(dx,dj)>0 and gap<0
        if z==1e5: assert gap>0
    fast=lambda p: fixedtime({i:g*(k*s[i]/a)**lam for i in s},p)
    print('z infinity time diff',pulses(fast,.05))
    for z in [.02,13.614]:
        v=A*k*z*.9
        predicted=v*np.array([-A*z*a+B*lam*g,lam*g])
        u=1e-5
        def state(i):
            return np.array(integrate(z,[(u,i[0]),(2*u,i[1]),(np.inf,'B')],stages=True,
                                      tol=1e-13)[1][:2])
        got=(state('AB')-state('BA'))/u**2
        print('pulse coefficient',z,predicted,got)
        np.testing.assert_allclose(got,predicted,rtol=.004)


def measurement():
    root=Path('../../audit/results/narval-measure1')
    def rows(name):
        with (root/(name+'.csv')).open() as f:
            return list(csv.DictReader(f))
    parents=rows('parents')
    mixed=rows('realized_mixed')
    marks=rows('landmarks')
    reported={(a['field'],a['comparison']):float(a['mean']) for a in rows('total_stats')}
    assert len(parents)==80 and sum(int(p['steps']) for p in parents)==48000
    assert len(mixed)==693 and all(not p['established'] for p in parents)
    print('measurement only: 80 parents, 693 triggers')
    for task in ('max','copy'):
        source=[p for p in marks if p['arm']==task+'A']
        assert len(source)==60
        def col(key):
            return np.array([float(p[key]) for p in source])
        l=col('fixed_lam')
        residual=col('fixed_le_eval_y')
        aligned=l*col('fixed_la_eval_y')
        total=col('fixed_lb_eval_y')
        np.testing.assert_allclose(residual+aligned,total,rtol=1e-10)
        print(task,'mean lambda, count >.5, residual aligned full, R',
              l.mean(),sum(l>.5),residual.mean(),aligned.mean(),total.mean(),residual.mean()/col('fixed_ee').mean())
        totals={}
        for p in parents:
            if not p['arm'].startswith(task): continue
            key=p['seed'],p['arm']
            pool=[r for r in mixed if (r['seed'],r['arm'])==key]
            assert len(pool)==int(p['mixed_real'])
            x=sum(float(r['eval_y']) for r in pool)
            totals[key]=np.array([float(p[i]) for i in ['draws','rM','delta_eval_x','delta_eval_y','delta_eval_m']]+[x,float(p['delta_eval_y'])-x])
        pairs=np.array([v-totals[seed,task+'B'] for (seed,arm),v in totals.items() if arm==task+'A'])
        assert pairs.shape==(20,7)
        avg=pairs.mean(0)
        for val,field in zip(avg,['draws','rM','delta_eval_x','delta_eval_y','delta_eval_m','real_I_eval_y','real_B_eval_y']):
            np.testing.assert_allclose(val,reported[field,task+'A-'+task+'B'],atol=2e-8)
        print('A-B draws W dx dy dm X Z:',*avg)
        print('descriptive dy/dx, dy - mean(lambda)*dx',avg[3]/avg[2],avg[3]-l.mean()*avg[2])

def shared():
    # Asymmetric two-prompt limit, j1+j2 as independent variable.
    K=np.array([[1.5,.4],[.4,1.8]])
    z=np.array([13.614,4.6004])
    l=np.array([.5,.3])
    def run(stages,tol=1e-10):
        state=np.zeros(4)
        start=0.
        for end,arm in stages:
            def rhs(j,u):
                x=u[0]
                h=g*np.exp(l*x+K@u[1:3])+k
                return np.r_[A*(-z.sum()*(a*np.exp(x)-k*s[arm])+l@h),h,2]/h.sum()
            def stop(j,u): return u[-1]-end
            stop.terminal=True
            sol=solve_ivp(rhs,[start,40.],state,method='DOP853',
                          rtol=tol,atol=.05*tol,events=stop if np.isfinite(end) else None)
            assert sol.success
            start=sol.t[-1]
            state=sol.y[:,-1]
            assert abs(sum(state[1:3])-start)<1e-9
            if start==40: return state[-1]
    print('asymmetric shared')
    compare(run)
    for name in ['AA','AB','BA','BB']:
        spec=plan(name,.18)
        assert abs(run(spec)-run(spec,1e-12))<2e-8

if __name__=='__main__':
    study()
    shared()
    measurement()
