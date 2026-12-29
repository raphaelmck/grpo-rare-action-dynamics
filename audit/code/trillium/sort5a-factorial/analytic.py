"""Cross-check jumps by exact sums and heterogeneous sign convolution."""
from pathlib import Path
from math import comb
import csv
import sys
import numpy as np
from sensitivity import states, T, N, table

def exact_sign(wlt):
    # Number of wins and losses. No early truncation of the state space.
    dist=np.ones((1,1))
    for w,l,tie in wlt:
        pad=np.zeros((len(dist)+1,)*2)
        pad[1:,:-1]+=w*dist
        pad[:-1,1:]+=l*dist
        pad[:-1,:-1]+=tie*dist
        dist=pad
    assert abs(dist.sum()-1)<1e-10
    return sum(dist[w,l] for w in range(N+1) for l in range(w)
               if 40*sum(comb(w+l,k) for k in range(l+1))<=2**(w+l))

def run(root,mc,out):
    base,h,r=states(root)
    with (mc/"scenarios.csv").open() as source:
        rows={row["scenario"]:row for row in csv.DictReader(source) if row["neutral"]=="constant"}
    results=[]
    for lag in (300,900,1500):
        k=T-lag
        # A-only/P-only first hit no later than k is a non-tie.
        win,loss=(r[:,:2]*((1-r[:,3:4]**k)/(1-r[:,3:4]))).T
        tie=1-win-loss
        exposure=(1-(1-h[:,:,None])**np.arange(1,k+1)).sum(2)*(.5/T)
        mean=(exposure[:,0]-exposure[:,1]).mean()
        joint=(r[:,3]**(k-19)).mean()
        prob=exact_sign(zip(win,loss,tie))
        obs=rows["fixed_"+str(lag)]
        result=dict(lag=lag,mean_I=mean,I_ties=tie.mean(),I_wins=win.mean(),
                    joint_unconfirmed=joint,I_sign=prob)
        for key,expected in result.items():
            if key=="lag":
                continue
            assert abs(float(obs[key])-expected)<(.01 if key=="I_sign" else .002), (key,expected)
        results.append(result)
    table(out,"exact",results)
    print("PASS exact probability checks")
if __name__=="__main__":
    assert __debug__
    run(*map(Path,sys.argv[1:]))
