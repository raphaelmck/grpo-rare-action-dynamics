"""Independent checks of the natural-group decomposition and timing examples."""
from itertools import product
import csv
from pathlib import Path
import numpy as np
from scipy.special import softmax
from flow import R, mult, n, r
from shared_check import scalar, at_time, beta

def group_checks():
    rng=np.random.default_rng(749921)
    ids=np.array(list(product(range(3),repeat=8)))
    counts=np.eye(3,dtype=int)[ids].sum(1)
    index={tuple(row):i for i,row in enumerate(n)}
    idx=np.array([index[tuple(row)] for row in counts])
    rewards=r[ids]
    centered=rewards-rewards.mean(axis=1,keepdims=True)
    adv=centered/(rewards.std(axis=1,ddof=1,keepdims=True)+1e-4)
    adv[ids.min(1)==ids.max(1)]=0
    worst=0
    for trial in range(16):
        p=softmax(rng.normal(size=3)+[2,-.5,-2])
        q=softmax(rng.normal(size=3)+[2,-.7,-2])
        k=.1
        w=mult*np.prod(p**n,axis=1)
        feat=rng.normal(size=(3,7))
        a,b=feat[1:]-feat[0]
        score=feat-p@feat
        direct=(score[ids]*(adv+k*(q[ids]/p[ids]-1))[:,:,None]).mean(axis=1)
        raw=k*n*(q/p-1)/8
        KL=raw-raw.sum(1,keepdims=True)*p
        g=(R+KL)[:,1:]@np.stack([a,b])
        negative=g-R[:,2,None]*b
        np.testing.assert_allclose(g[idx],direct,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(w@KL,k*(q-p),atol=1e-12)
        # Direct change of references on a 7H1F group.
        delta=.09*q[1]/8
        h,f,m=p
        np.testing.assert_allclose(delta*(score[1]/f-7*score[0]/h),
            delta*((1/f-1+7*f/h)*a-m*(1/f-7/h)*b),atol=1e-13)
        W=w@R[:,2]
        P=np.prod(p[ids],axis=1)
        tag=ids[:,0]==2
        np.testing.assert_allclose(W,P[tag]@adv[tag,0],atol=1e-13)
        active=(n[:,2]>0)&(n[:,2]<8)
        pi=w[active].sum()
        np.testing.assert_allclose(pi,1-p[2]**8-(1-p[2])**8,atol=1e-13)
        # Actual nonlinear AdamW branch map, matched state, nonzero decay.
        u=rng.normal(size=7)
        panel=rng.normal(size=(5,7))
        val=lambda U:np.sin(U@panel.T).mean(axis=-1)
        l=np.cos(u@panel.T)@panel/5
        hist=rng.normal(size=7)*.03
        v=rng.uniform(.00001,.1,7)
        eta=.003
        q_t=.1/(1-.9**200)
        pre=lambda G:1/(np.sqrt((.999*v+.001*G*G)/(1-.999**200))+1e-8)
        step=lambda G:eta*(pre(G)*(hist+q_t*G)-.01*u)
        post=lambda G:val(u+step(G))
        diff=post(g)-post(negative)
        I=w@diff
        baseline=w@post(negative)-val(u)
        S=np.divide(diff,R[:,2],out=np.zeros_like(diff),where=active)
        dP=pre(g)-pre(negative)
        dG=g-negative
        base=pre(0.)
        geom=eta*q_t*W*((l*base)@b)
        current=eta*q_t*w@(((pre(g)+pre(negative))/2-base)*dG+dP*(g+negative)/2)@l
        memory=eta*w@(dP*hist)@l
        residual=w@(diff-(step(g)-step(negative))@l)
        estimates=np.array([P@post(direct)-val(u)-baseline,
           pi*np.average(diff[active],weights=w[active]),W*np.average(S,weights=w*R[:,2]),
           P[tag]@(adv[tag,0]*S[idx[tag]]),geom+current+memory+residual])
        worst=max(worst,float(abs(estimates-I).max()))
        np.testing.assert_allclose(estimates,I,rtol=1e-10,atol=1e-13)
        # Local gain times transfer only for the frozen direction.
        local=eta*q_t*np.dot(b*base,b)
        transfer=np.dot(l*base,b)/np.dot(b*base,b)
        np.testing.assert_allclose(geom,W*local*transfer,atol=1e-14)
    print('16 states, 6561 ordered groups each, worst drift-identity error',worst)

def clocks():
    sol=scalar(13.614)
    print('feature Gram scale, integrated exposure at scaled time .1, scaled confirmation time')
    exposures=[]
    for d in (1.,.5,.1,.01):
        j=at_time(sol,d*.1,1)
        E=8*(j-.1*d*.1)/(beta-.1)/d
        exposures.append(E)
        print(d,E,sol.y[1,-1]/d)
    assert np.all(np.diff(exposures)>0)

def endpoints():
    for task in ('anchor','copyanchor'):
        with Path(f'../../audit/results/narval-{task}1/seeds.csv').open() as f:
            rows=list(csv.DictReader(f))
        arm=lambda key:np.array([float(x['established'] or np.inf) for x in rows if x['anchor']==key])
        A,B=arm('A'),arm('B')
        capped=np.minimum(B,2400)-np.minimum(A,2400)
        times=np.arange(2400)
        area=(A[:,None]<=times).sum()-(B[:,None]<=times).sum()
        assert area==capped.sum()
        print(task,'A/B events, jointly censored, area/20',sum(A<=2400),sum(B<=2400),
              sum((A>2400)&(B>2400)),area/20)
    # Verify that a tiny path perturbation cannot change the streak score by more.
    rng=np.random.default_rng(1113)
    score=lambda y:np.lib.stride_tricks.sliding_window_view(y,20).min(1).max()-.1
    for _ in range(100):
        y=rng.random(200)
        other=y+rng.normal(size=len(y))*.01
        assert abs(score(y)-score(other))<=np.max(abs(y-other))+1e-15

if __name__=='__main__':
    group_checks()
    clocks()
    endpoints()
