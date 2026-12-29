"""Post hoc diagnostics on frozen stream contrasts. No refitting or exclusions."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import t
root=Path('results')
def save(name,rows):
    with (root/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def main():
    with (root/'streams.csv').open() as f:
        data={(int(r['seed']),r['contrast']):r for r in csv.DictReader(f) if r['panel']=='test' and r['update']=='100'}
    seeds=sorted({s for s,_ in data})
    cols=[('ar_lora',k) for k in ('L','C','MH','M_pp')]+[('interaction','MH')]
    x=np.array([[float(data[s,k][m]) for k,m in cols] for s in seeds])
    assert x.shape==(30,5)
    np.testing.assert_allclose(x[:,0]+x[:,1],x[:,2],atol=2e-12)
    rows=[]
    for i,seed in enumerate(seeds):
        y=np.delete(x,i,axis=0)
        mu=y.mean(0)
        hw=t.ppf(.975,28)*y.std(0,ddof=1)/np.sqrt(29)
        for j,(k,m) in enumerate(cols):
            rows.append(dict(excluded=seed,contrast=k,metric=m,without=mu[j],lower=mu[j]-hw[j],upper=mu[j]+hw[j]))
    save('stream-influence.csv',rows)
    # Hypothetical effects, consistent with the exact accounting identity.
    shifts=np.array([.01,-.02,-.01,-.10,.05])
    rng=np.random.default_rng(864003)
    z=(x-x.mean(0))*np.sqrt(30/29)
    plans=[]
    for n in [30,350,403,500,600]:
        counts=rng.multinomial(n,np.full(30,1/30),size=50000)
        mu=(counts@z)/n
        half=t.ppf(.975,n-1)*np.sqrt(((counts@(z*z))-n*mu**2)/(n*(n-1)))
        passed=(mu+shifts)*np.sign(shifts)>half
        mechanism=passed[:,:3].all(1)
        plans.append(dict(n=n,mechanism=mechanism.mean(),mechanism_and_interaction=(mechanism&passed[:,4]).mean(),
                          all_five=passed.all(1).mean(),min_marginal_coverage=(abs(mu)<=half).mean(0).min()))
    save('joint-scenario.csv',plans)
if __name__=='__main__':main()
