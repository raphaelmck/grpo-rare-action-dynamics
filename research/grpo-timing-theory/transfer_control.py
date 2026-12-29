"""Mechanism controls. Sampled first step and a deterministic full-gradient counterfactual."""
from math import comb
import numpy as np
from transfer_check import x,z,r,L,D,p,tree,train,flow,bank,test,split,gap
from transfer_paths import run

def exact(w,flat=False):
    # Return two policy gradients in head coordinates. No differentiation of sampling.
    out = []
    for a in range(2):
        prob = tree.softmax(z[:64]+x[:64]@w[a])
        mass = tree.leaves(prob,3)
        fmass = mass*(r[:64]==1)
        f = fmass.sum(1)
        visits = flow(mass).sum(2,keepdims=True)
        g = .1*visits*(bank[a]-prob)
        if not flat:
            # Expected summed negative advantage weight on F, incl. division by G.
            coeff = 0.
            for k in range(1,8):
                ret = np.where(np.arange(8)<k,-1.7,0.)[None,:]
                weight = -train.advantage(ret)[0,:k].sum()/8
                coeff += comb(8,k)*f**k*(1-f)**(8-k)*weight
            dif = flow(fmass/f[:,None]-(mass-fmass)/(1-f[:,None]))
            g -= coeff[:,None,None]*(dif-dif.sum(2,keepdims=True)*prob)
        out.append((x[:64].transpose(0,2,1)@g).mean(0)/3)
    return np.array(out)

def full(opt,rate,flat):
    w = np.zeros((2,64,10))
    m,v = 0.,0.
    for t in range(1,101):
        g = exact(w,flat)
        if t==1:
            np.testing.assert_allclose(g[0]-g[1],D.sum(0).mean(0),atol=2e-15)
        if opt=='adam':
            m,v = .9*m+.1*g,.999*v+.001*g*g
            w += rate*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        else:
            w += rate*g
    print('full',flat,opt,rate,gap(split(w,test))[0].round(7))

def first_step():
    rng = np.random.default_rng(591312)
    res = []
    for _ in range(256):
        ids = np.repeat(rng.integers(64,size=256),2)
        u = np.repeat(rng.random((256,8,3)),2,axis=0)
        nodes,tokens,probs,states,leaf = train.sample(x,z,np.zeros((512,64,10)),ids,u)
        q = bank[(np.arange(512)%2)[:,None,None],ids[:,None,None],nodes,tokens]
        label = r[ids[:,None],leaf]
        adv = train.advantage(np.where(label==1,-1.7,0.))
        g,_ = train.gradient(states,probs,tokens,q,adv,np.full(512,.1))
        res.append(np.stack([(gap(d)*l).sum((1,2))
                     for d in [g,g/(abs(g)+1e-8)] for l in [L[ids[::2]],L[test].mean(0)]],1))
    v = np.concatenate(res)
    print('First-step tangent per unit rate, raw self/test then Adam self/test. MC mean, SE')
    print(v.mean(0),v.std(0,ddof=1)/np.sqrt(len(v)))

if __name__ == '__main__':
    first_step()
    print('total, linear, norm, mix, Mpp')
    for flat in [False,True]:
        for opt,rate in [('sgd',.003),('sgd',.03),('adam',.003)]:
            full(opt,rate,flat)
    # Reuse the 192 ordinary-geometry IDs. Extra conditions, not extra replicates.
    seeds = 8379001+10*np.arange(192)
    for opt,rate,mode in [('sgd',.003,'sample'),('sgd',.03,'sample'),('adam',.003,'prefix')]:
        v = np.vstack([gap(split(run(b,opt=opt,rate=rate,mode=mode),test)) for b in np.split(seeds,6)])
        print('stochastic',opt,rate,mode,v.mean(0).round(7),'SE',(v.std(0,ddof=1)/np.sqrt(len(v))).round(7))
