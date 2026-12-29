"""Run from this directory with ../../.venv/bin/python -B cumulative_check.py."""
from pathlib import Path
from itertools import product
import subprocess
import tempfile
import numpy as np
from flow import n,R,r,mult

def checks():
    # Independent ordered-draw check of trigger, control variates and second moments.
    rng=np.random.default_rng(9881)
    ids=np.array(list(product(range(3),repeat=8)))
    cnt=np.eye(3,dtype=int)[ids].sum(1)
    idx={tuple(row):k for k,row in enumerate(n)}
    cs=np.array([idx[tuple(row)] for row in cnt])
    reward=r[ids]
    adv=(reward-reward.mean(1,keepdims=True))/(reward.std(1,ddof=1,keepdims=True)+.0001)
    adv[ids.min(1)==ids.max(1)]=0
    rr=(adv*(ids==2)).mean(1)
    np.testing.assert_allclose(rr,R[cs,2],atol=1e-13)
    for _ in range(10):
        p=rng.dirichlet([5.,2.,1.])
        prob=p[ids].prod(1)
        w=mult*np.prod(p**n,axis=1)
        pi=1-(1-p[2])**8-p[2]**8
        active=R[:,2]>0
        np.testing.assert_allclose(w[active].sum(),pi,atol=1e-13)
        y=R[:,2]*rng.normal(size=45)
        rest=rng.normal(size=45)
        projected=R[:,2]*rng.normal(size=45)
        I=w@y; mu=I/pi
        condvar=w[active]@((y[active]-mu)**2)/pi
        var=pi*condvar+pi*(1-pi)*mu**2
        np.testing.assert_allclose(prob@(y[cs]-I)**2,var,atol=1e-13)
        np.testing.assert_allclose(prob@(y[cs]+rest[cs]),I+w@rest,atol=1e-13)
        for h in [R[:,2],projected]:
            cv=y[cs]-h[cs]+w@h
            np.testing.assert_allclose(prob@cv,I,atol=1e-13)
            np.testing.assert_allclose(prob@(cv-I)**2,w@((y-h-w@(y-h))**2),atol=1e-13)
    # Finite two-stage tree. The second conditional expectation reacts to X.
    for sign in [-1,1]:
        rows=[]
        for x,z in product([0,1],repeat=2):
            cond=1-x if sign==-1 else x
            actual=np.array([x,z*cond/.9]); expected=np.array([.5,cond])
            weights=.5*(.9 if z else .1)
            rows.append([weights,actual.sum(),expected.sum(),.25+cond**2/9])
        w,a,b,v=np.array(rows).T
        assert abs(w@(a-b))<1e-14
        assert abs(w@(a-b)**2-w@v)<1e-14
        va=w@(a-w@a)**2; vb=w@(b-w@b)**2
        print("tree sign, realised variance, compensator variance",sign,float(va),float(vb))
        assert np.sign(va-vb)==sign
    # One selected time per stratum. Check conditional design variance exactly.
    st=np.array([[.1,.12,.17],[.14,.08,.11]])
    sample=np.array([3*(st[0,i]+st[1,j]) for i,j in product(range(3),repeat=2)])
    np.testing.assert_allclose(sample.mean(),st.sum())
    np.testing.assert_allclose(sample.var(),9*st.var(axis=1).sum())
    # Hidden Adam momentum. Only step 1 has an active parameter direction.
    p=np.array([.927,.068,.005]); w=mult*np.prod(p**n,axis=1)
    def trajectory(rew):
        first=np.zeros_like(rew);second=np.zeros_like(rew);x=np.zeros_like(rew)
        history=[]
        for t in range(1,22):
            g=rew if t==1 else 0.
            first=.9*first+.1*g; second=.999*second+.001*g*g
            x+=first/(1-.9**t)/(np.sqrt(second/(1-.999**t))+1e-8)
            odds=.005/.995*np.exp(8*np.maximum(0,x-1.2))
            history.append(odds/(1+odds))
        return np.array(history)
    full=trajectory(R[:,2]); deletion=trajectory(np.zeros(45))
    assert np.array_equal(full[0],deletion[0]) and deletion.max()<.1
    reaches=np.all(full[1:]>=.1,axis=0)
    assert np.array_equal(reaches,R[:,2]>0)
    print('Adam example, expected immediate sum, incidence contrast at 21',0,float(w@reaches))
    assert R[R[:,2]>0,2].min()>.09

    # Same parent and one-step readouts, different deletion continuation.
    parent=R[:,1:]
    minus=parent.copy()
    minus[:,1]=0
    target=np.all(n==[6,1,1],axis=1)
    center=1.9*minus[target][0]
    def distance(x):
        return np.linalg.norm(x-center,axis=1)
    def bump(x):
        return .005+.195*np.maximum(1-(distance(x)/.001)**2,0)**2
    assert -.57935<center[0]<-.57933
    assert min(distance(parent).min(),distance(minus).min())>.11
    assert distance(1.9*parent).min()>.008
    assert distance(1.9*minus[~target]).min()>.0017
    for observed in [np.zeros_like(parent),parent,minus,1.9*parent]:
        assert np.all(bump(observed)==.005)
    assert np.array_equal(bump(1.9*minus)>=.1,target)
    np.testing.assert_allclose(w[target].sum(),56*.927**6*.068*.005)
    print("hidden continuation center, P minus D",center[0],-float(w[target].sum()))

    # Conditional Bernoulli thinning and its variance estimate.
    effects=np.array([.024,-.01,.07])
    incl=np.array([.15,.9,.42])
    keep=np.array(list(product([0,1],repeat=3)))
    mass=np.where(keep,incl,1-incl).prod(axis=1)
    ht=keep@(effects/incl)
    v=(1-incl)@((effects**2)/incl)
    np.testing.assert_allclose(mass@ht,effects.sum())
    np.testing.assert_allclose(mass@((ht-effects.sum())**2),v)
    np.testing.assert_allclose(mass@keep@((1-incl)*effects**2/incl**2),v)
    print("ordered groups, trees, strata, thinning and delayed effects: passed")

def study(a):
    for opt in [0,1]:
        for t in [600,2400]:
            A,B=[a[(a['adam']==opt)&(a['arm']==arm)&(a['t']==t)] for arm in [0,1]]
            assert len(A)==len(B)==192 and np.all(A['seed']==B['seed'])
            print('\n', 'Adam' if opt else 'SGD',t)
            for label,x in zip('AB',[A,B]):
                print(label,'mean forks %.3f, mean total %.8g, sd %.8g'%(x['forks'].mean(),x['enumI'].mean(),x['enumI'].std(ddof=1)))
                print('method : pathRMSE_from_bracket empirical_RMSE mean_error MC_SE_of_error sd_across_seeds')
                for method,var in [('natural','vY'),('cheap','vC'),('linear','vR'),('time','vTime'),('partial','vPart'),('noise','vTot')]:
                    error=x[method] if method=='noise' else x[method]-x['enumI']
                    print(method,*('%.7g'%i for i in [np.sqrt(x[var].mean()),np.sqrt((error**2).mean()),error.mean(),error.std(ddof=1)/np.sqrt(len(x)),x[method].std(ddof=1)]))
                print('event counts and brackets: hits mgf_low mgf_high outside_mgf range_low range_high outside_range')
                print(*(int(x[f].sum()) for f in ['hit','lo','hi','bad','hlo','hhi','hbad']))
                print('mean final width mgf %.6g range %.6g'%(x['width'].mean(),x['hw'].mean()))
            for method in ['enumI','natural','cheap','linear','time','partial']:
                d=A[method]-B[method]
                print('paired',method,'mean %.7g SE %.7g'%(d.mean(),d.std(ddof=1)/np.sqrt(len(d))))
            print('paired, A lower minus B upper, A upper minus B lower, either path outside mgf:',
                  int(sum(A['lo']-B['hi'])),int(sum(A['hi']-B['lo'])),int(sum(np.maximum(A['bad'],B['bad']))))

if __name__=='__main__':
    checks()
    with tempfile.TemporaryDirectory() as tmp:
        binary=Path(tmp)/'cumulative'
        subprocess.run(['c++','-std=c++17','-O3','-Wall','-Wextra','cumulative_mc.cpp','-o',binary],check=True)
        text=subprocess.check_output([binary],text=True)
        study(np.genfromtxt(text.splitlines(),names=True))
