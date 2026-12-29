"""Protocol scoring from complete, prevalidated raw panels. No training or archive CLI."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest, t
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from estimands import score, T, N
from tracecheck import exact, contact, split_effect, probs

HISTORIES=("A","P")
CELLS=("A+","P+","A0","P0")
LANDMARKS=(120,300,600,1200,1800,T)

def block(panels,groups):
    """Call only after the archived pair receipts and traces pass validation."""
    if len(panels)!=4 or len(groups)!=4:
        raise ValueError("four cells required")
    x=[]
    for z,g in zip(panels,groups):
        if (z.shape!=(T+1,128,3) or z.dtype!=np.float32 or not np.isfinite(z).all()
            or g.shape!=(T,8) or g.dtype.kind not in "iu" or g.min()<0 or g.max()>2):
            raise ValueError("invalid input")
        x.append(probs(z)[:,:,2].mean(1))
    records=[]
    for h in range(2):
        tau=contact(groups[h])
        if tau!=contact(groups[h+2]):
            raise ValueError("contact mismatch")
        exact(groups[h][:tau],groups[h+2][:tau])
        exact(panels[h][:tau],panels[h+2][:tau])
        records.append(split_effect(x[h],x[h+2],tau))
    return np.stack(x),records

def confirmed(x):
    y=np.cumsum(x[:,:,1:]>=.1,axis=-1,dtype=np.int32)
    count=y[:,:,19:]-np.concatenate([np.zeros_like(y[:,:,:1]),y[:,:,:-20]],axis=2)
    hit=count>=20
    event=hit.any(2)
    return np.where(event,20+hit.argmax(2),T),event

def summarize(v,index,student=False):
    v=np.asarray(v,float)
    assert v.shape==(N,) and np.isfinite(v).all()
    q=lambda a:np.quantile(a,[.025,.975],method="linear").tolist()
    sample=v[index]
    loo=(v.sum()-v)/(N-1)
    out=dict(mean=float(v.mean()),median=float(np.median(v)),sd=float(v.std(ddof=1)),
             positive=int((v>0).sum()),zero=int((v==0).sum()),negative=int((v<0).sum()),
             mean95=q(sample.mean(1)),median95=q(np.median(sample,1)),
             loo=[float(loo.min()),float(loo.max())])
    if student:
        d=float(t.ppf(.975,N-1))*out["sd"]/np.sqrt(N)
        out["student95"]=[float(v.mean()-d),float(v.mean()+d)]
    return out

def analyze(blocks):
    if set(blocks)!=set(range(N)):
        raise ValueError("all 30 blocks required")
    x=np.stack([blocks[j][0] for j in range(N)])
    raw=score(x)
    w,l=raw["wins"],raw["losses"]
    nd=w+l
    decisions={k:raw[k] for k in ("wins","losses","ties","p","sign_decision",
                                 "practical_point_forecast")}
    decisions.update(non_tie_fraction=w/nd if nd else None,
                     all_fractions=[w/N,(N-nd)/N,l/N],
                     cp95=list(binomtest(w,nd).proportion_ci(method="exact")) if nd else None,
                     opposing_mean=bool((w-l)*raw["D"].mean()<0))
    times,event=confirmed(x)
    contrasts={k:raw[k] for k in ("D","N","I","total")}
    contrasts["baseline"]=x[:,0,0]-x[:,1,0]
    contrasts["neutral_raw"]=raw["raw"][:,2]-raw["raw"][:,3]
    for k,c in enumerate(CELLS):
        contrasts["b_"+c]=x[:,k,0]
        contrasts["U_"+c]=raw["raw"][:,k]
        contrasts["G_"+c]=raw["gain"][:,k]
        contrasts["time_"+c]=times[:,k]
        contrasts["confirmed_"+c]=event[:,k]
    for k,h in enumerate(HISTORIES):
        contrasts["C_"+h]=raw["bonus_effect"][:,k]
    # One index matrix for all quantities. Each row samples complete blocks.
    index=np.random.default_rng(2789002).integers(0,N,size=(100000,N))
    joint=[]
    bins={}
    for j in range(N):
        row={"block":j}
        for k,h in enumerate(HISTORIES):
            part=blocks[j][1][k]
            assert abs(part["contribution"]-contrasts["C_"+h][j])<2e-15
            row[h]=part
        row["interaction"]=float(raw["I"][j])
        joint.append(row)
    contact_summary={}
    for h in HISTORIES:
        conditional=[r[h]["conditional"] for r in joint if r[h]["tau"] is not None]
        cond=np.array(conditional,float)
        contact_summary[h]=dict(observed=len(cond),no_contact=N-len(cond),
            conditional_median=float(np.median(cond)) if len(cond) else None,
            conditional_quartiles=np.quantile(cond,[.25,.75]).tolist() if len(cond) else None,
            signed_counts=[int((cond>0).sum()),int((cond==0).sum()),int((cond<0).sum())],
            cumulative_contribution=float(T*contrasts["C_"+h].mean()))
        contrasts["fraction_"+h]=np.array([r[h]["fraction"] for r in joint])
        contrasts["contact_"+h]=np.array([r[h]["tau"] is not None for r in joint])
    contrasts["fraction_A_minus_P"]=contrasts["fraction_A"]-contrasts["fraction_P"]
    contrasts["contact_A_minus_P"]=contrasts["contact_A"].astype(int)-contrasts["contact_P"]
    left=0
    for right in (*LANDMARKS,None):
        name=f"{left+1}-{right}" if right is not None else "no contact"
        cols=[]
        for h in HISTORIES:
            def active(tau):
                return tau is None if right is None else tau is not None and left<tau<=right
            mask=np.asarray([active(r[h]["tau"]) for r in joint])
            values=contrasts["C_"+h]*mask
            cols.append(values)
            bins[h+" "+name]=dict(count=int(mask.sum()),full_denominator=summarize(values,index))
        bins["I "+name]=summarize(cols[0]-cols[1],index)
        if right is not None:
            left=right
    for h in HISTORIES:
        assert abs(sum(v["full_denominator"]["mean"] for k,v in bins.items()
                       if k.startswith(h+" "))-contrasts["C_"+h].mean())<2e-15
    assert abs(sum(v["mean"] for k,v in bins.items() if k.startswith("I "))-raw["I"].mean())<2e-15
    stats={k:summarize(v,index,k in ("D","I")) for k,v in contrasts.items()}
    lo,hi=stats["total"]["mean95"]
    decisions["benchmark_interval"]="supports" if lo>=.05 else "excludes" if hi<.05 else "spans"
    return dict(decisions=decisions,statistics=stats,contact_joint=joint,contact_bins=bins,contact_summary=contact_summary,
                blocks={k:v.tolist() for k,v in contrasts.items()})
