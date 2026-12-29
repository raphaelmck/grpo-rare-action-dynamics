"""Prespecified paired estimates. One matched block is one observation."""
import numpy as np
from scipy.stats import binomtest,t
from study import ARMS

D0="A0-B0"
DP="A0-P0"
PLUS="A+-B+"


def effects(a):
    assert set(a)==set(ARMS)
    ap,bp,az,bz,pz=[np.asarray(a[k],float) for k in ARMS]
    z=az-bz
    plus=ap-bp
    ba=ap-az
    bb=bp-bz
    np.testing.assert_allclose(plus-z,ba-bb,atol=2e-11)
    np.testing.assert_allclose(az-pz+pz-bz,z,atol=2e-11)
    return {D0:z,DP:az-pz,"P0-B0":pz-bz,PLUS:plus,"A+-A0":ba,"B+-B0":bb,
            "reference_mean":(z+plus)/2,"bonus_mean":(ba+bb)/2,"interaction":plus-z}


def sign(x):
    assert np.isfinite(x).all()
    w,l=int((x>0).sum()),int((x<0).sum())
    n=w+l
    bt=binomtest(w,n,.5,alternative="two-sided") if n else None
    p=float(bt.pvalue) if n else 1.
    return dict(wins=w,losses=l,ties=len(x)-n,p=p,
                fraction=w/n if n else None,exact95=list(bt.proportion_ci()) if n else None,
                proportions=[w/len(x),(len(x)-n)/len(x),l/len(x)],
                mean=float(x.mean()),discordant=bool((w-l)*x.mean()<0))


def decisions(arms,technical=False):
    diffs=effects(arms)
    scores={}
    gate=True
    for name in (D0,DP):
        v=sign(diffs[name])
        v["status"]=("primary" if name==D0 else "confirmatory secondary" if gate else "descriptive")
        positive=v["p"]<=.05 and v["wins"]>v["losses"]
        v["decision"]=("unscored" if technical or not gate else "supported" if positive else
                       "contradicted" if v["p"]<=.05 else "inconclusive")
        if technical:
            v["status"]="technical only"
        scores[name]=v
        gate=positive
    for k in (D0,DP,PLUS,"interaction","P0-B0"):
        x=diffs[k]
        sd=x.std(ddof=1)
        half=t.ppf(.975,len(x)-1)*sd/np.sqrt(len(x))
        loo=(x.sum()-x)/(len(x)-1)
        scores.setdefault(k,{})
        scores[k].update(mean=float(x.mean()),mean_t95=[x.mean()-half,x.mean()+half],
                         leave_one_out=[loo.min(),loo.max()],degenerate=bool(sd==0))
    scores["correlation"]=float(np.corrcoef(diffs[D0],diffs[PLUS])[0,1]) if (
        np.ptp(diffs[D0])>0 and np.ptp(diffs[PLUS])>0) else None
    return scores


class Bootstrap:
    def __init__(self,n):
        self.n=n
        ix=np.random.default_rng(2719002).integers(0,n,(100000,n))
        self.ix=ix
        self.weights=(ix==0).mean(1) if n==2 else None
        self.cache={}

    def intervals(self,x):
        key=x.tobytes()
        if key in self.cache:
            return self.cache[key]
        if np.ptp(x)==0:
            res=[float(x[0])]*4
        elif self.n==2:
            # There are only three possible resampled means/medians.
            q=np.quantile(self.weights,[.025,.975])
            res=sorted(x[1]+q*(x[0]-x[1]))*2
        else:
            assert self.n==30
            v=x[self.ix]
            means=v.mean(1)
            med=np.median(v,axis=1,overwrite_input=True)
            res=list(np.quantile(means,[.025,.975]))+list(np.quantile(med,[.025,.975]))
        self.cache[key]=res
        return res

    def summary(self,x):
        assert x.shape==(self.n,) and np.isfinite(x).all()
        w,l=int((x>0).sum()),int((x<0).sum())
        return [float(x.mean()),float(np.median(x)),float(x.std(ddof=1)),w,self.n-w-l,l,
                *self.intervals(x)]
