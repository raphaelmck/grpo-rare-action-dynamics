"""Read the frozen measurement archive only. No training or prospective re-scoring."""
from pathlib import Path
import csv, gzip, hashlib, json, tarfile
import numpy as np
from pilot import schedule
from measure_math import N, REW, MIX, MULT
from measurement import config, TIMES, LANDMARKS

ARCHIVE="d9a3046a841907b801a828f1c6e1c164b4637e9f5ac8e639b2619e59ae23aff5"
ROOT=Path(__file__).resolve().parents[2]/"results"
DEST=ROOT/"narval-switch-prep"

def audit():
    path=ROOT/"narval-measure1"/"measure.tar"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ARCHIVE
    DEST.mkdir(exist_ok=True)
    records,states,steps=[],[],[]
    worst=np.zeros(2)
    with tarfile.open(path) as a:
        for i in range(80):
            def get(name):
                return json.loads(gzip.decompress(a.extractfile(f"results/{i}/{name}.json.gz").read()))
            parent=get("parent")
            c=config(i)
            assert c==parent["config"]
            schedule_i,uniform=schedule(c["seed"],2400)
            history=parent["history"]
            assert len(history)==600
            p=np.array([r["p"] for r in history])
            w=MULT*(p[:,None,:]**N).prod(2)
            pi=w[:,MIX].sum(1)
            W=w@REW[:,2]
            prev=np.array(parent["initial"][1:])
            init=prev.copy()
            sums=np.zeros((5,2))
            nt=0
            coef=np.zeros(2)
            meta=dict(index=i,seed=c["seed"],arm=c["task"]+c["arm"])
            for j,r in enumerate(history):
                t=j+1
                assert (r["prompt"],r["uniform"],r["step"])==(schedule_i[j],uniform[j],t)
                d=r["natural"]
                assert d==np.searchsorted(p[j].cumsum()[:2],uniform[j],side="right").tolist()
                n=d.count(2)
                active=0<n<8
                cur=np.array(r["eval"][1:])
                minus=cur
                rm=np.dot(np.equal(d,2),r["advantages"])/8
                if active or t in LANDMARKS or t in TIMES[c["block"]]:
                    z=get("probe-"+str(t))
                    assert z["draws"]==d and z["mixed"]==active
                    assert z["pre"][7:9]==prev.tolist()
                    states.append([i,t,int(active),int(z["mark"]),int(z["strat"])])
                    if active:
                        nt+=1
                        full,drop=[z["branches"][k] for k in ("real","realminus")]
                        assert full["actual"] and drop["actual"] and drop["mode"]=="minusM"
                        assert full["n"]==drop["n"]==z["actual"]
                        assert full["kl"]==drop["kl"] and full["reward"][0]==drop["reward"][0]
                        assert drop["reward"][1]==0 and abs(full["reward"][1]-rm)<2e-6
                        assert full["post"][6:9]==r["eval"]
                        minus=np.array(drop["post"][7:9])
                        assert z["realized"][7:9]==(cur-minus).tolist()
                if not active: assert rm==0
                x=cur-minus
                rem=minus-prev
                cv=x-coef*(rm-W[j])
                sums+=np.array([x,rem,x*x,cv,(x-coef*rm)**2])
                steps.append(dict(**meta,t=t,trigger=int(active),rm=rm,expected_rm=W[j],pi=pi[j],
                    expected_draws=8*p[j,2],draws=n,**{k+'_'+v:a[l] for k,a in
                    zip(['X','Z','X2','lagged','coef'],[x,rem,x*x,cv,coef]) for l,v in enumerate(['y','m'])}))
                if active: coef=x/rm
                prev=cur
                worst=np.maximum(worst,abs(sums[0]+sums[1]-(cur-init)))
            records.append(dict(**meta,triggers=nt,**{k+'_'+v:a[l] for k,a in
                zip(['X','Z','X2','lagged','resid2','change'],[*sums,prev-init]) for l,v in enumerate(['y','m'])}))
    assert len(states)==1403 and sum(s[2] for s in states)==693 and max(worst)<1e-12
    print("verified 48000 updates, 693 triggers, 1403 states. Max prefix error y,m",worst)
    with (DEST/'states.tsv').open('w') as f:
        for s in sorted(states,key=lambda a:(a[1]!=600,not a[3],a[0]%4>=2 if a[1]==600 else False,a[0]%2,not a[2],a[0],a[1])):
            print(*s,sep='\t',file=f)
    for name,rows in [('cumulative.csv',records),('accounting.csv.gz',steps)]:
        with (gzip.open(DEST/name,'wt') if name.endswith('.gz') else (DEST/name).open('w')) as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    for task,j in [('max',0),('copy',2)]:
        for label in ('X_m','Z_m','change_m','lagged_m','X_y','Z_y','change_y','lagged_y'):
            a=np.array([r[label] for r in records]).reshape(20,4)
            d=a[:,j]-a[:,j+1]
            loo=(d.sum()-d)/19
            print(task,label,'A B diff SD SE LOO min max',*['%.8g'%u for u in
                (a[:,j].mean(),a[:,j+1].mean(),d.mean(),d.std(ddof=1),d.std(ddof=1)/np.sqrt(20),loo.min(),loo.max())])
if __name__=="__main__": audit()
