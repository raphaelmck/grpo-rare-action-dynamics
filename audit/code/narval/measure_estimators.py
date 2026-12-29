"""Conditional first-order plus stratified exact-forward residual and forecast statistics."""
import numpy as np
from measure_math import N,IND,REPLACED,KEYS,REW,MIX,counts,select

ORDER=("carry","kl","flag","I","B","total","replace","observed")


def reduce_state(z,block):
    w,k=counts(z["p"],z["q"])
    weights,draws,mass=select(w,block,z["t"])
    # NumPy integer powers differ by up to 3.34e-16 relative across the
    # two hosts. Verify, then use Narval's recorded values for estimation.
    np.testing.assert_allclose(w,z["w"],rtol=1.e-15,atol=0.)
    np.testing.assert_array_equal(k,z["k"])
    assert draws==z["sampled"] and abs(z["tail"]-mass)<1e-14
    recorded={int(i):v for i,v in z["weights"].items()}
    assert recorded.keys()==weights.keys()
    np.testing.assert_allclose([weights[i] for i in recorded], list(recorded.values()),rtol=1.e-15,atol=0.)
    w,weights,mass=np.asarray(z["w"]),recorded,z["tail"]
    full,minus,kl,other=np.array(z["linear"])
    zero=np.array(z["zero_linear"])
    # Every row is progress relative to the same pre-update state.
    def components(x,y,l,h,sub):
        return np.stack((h,l-h,y-l,x-y,y,x,x-sub))
    lin=components(full,minus,kl,np.broadcast_to(zero,full.shape),full[REPLACED])
    all45=np.einsum("i,kij->kj",w,lin)
    pre=np.array(z["pre"])[:9]
    def actual(key):
        return np.array(z["branches"][key]["post"][:9])-pre
    err={}
    for n in weights:
        x=actual(f"full{n}")
        y=actual(f"drop{n}")
        l=actual(f"kl{n}")
        sub=actual(f"full{REPLACED[n]}")
        err[n]=components(x,y,l,actual("zero"),sub)-lin[:,n]
    estimate=all45+sum(weights[n]*err[n] for n in weights)
    se2=(mass**2/4*np.var([err[n] for n in draws],axis=0,ddof=1)
         if draws else np.zeros_like(estimate))
    np.testing.assert_allclose(estimate[:4].sum(0),estimate[5],atol=1e-11)
    np.testing.assert_allclose(estimate[3]+estimate[4],estimate[5],atol=1e-11)
    # The residual is zero outside mixed-M for the pure reward contrast.
    assert np.allclose(lin[3,~MIX],0.)
    extra={"observed":actual("observed"),"innovation":actual("observed")-estimate[5],
           "reversed_flag_linear":w@(full-other),"reversed_miss_linear":w@(other-kl)}
    # Decomposition of direct mixed-pair AdamW contrasts, also corrected against
    # the first-order two-gradient approximation for the total pure response.
    for name,values in (("",estimate),("linear_",all45),("var_",se2)):
        extra.update({name+key:v for key,v in zip(ORDER,values)})
    for name,get in (("fixed",lambda d:d["parts"][0]),("current1",lambda d:d["parts"][1]),
                     ("current2",lambda d:d["parts"][2]),("momentum",lambda d:d["parts"][3]),
                     ("residual",lambda d:d["residual"]),("rounding",lambda d:d["rounding"])):
        extra["sample_"+name]=sum(weights[n]*np.array(get(z["contrasts"][f"pure{n}"]))
                                  for n in weights if MIX[n])
    extra["sample_I"]=sum(weights[n]*np.asarray(z["contrasts"][f"pure{n}"]["value"][:9])
                          for n in weights if MIX[n])
    np.testing.assert_allclose(sum(extra["sample_"+k] for k in ("fixed","current1","current2",
        "momentum","residual")),extra["sample_I"],atol=1.e-10)
    return extra


def forecast_row(z):
    g=z["geometry"]
    out={}
    for key in ("raw","fixed"):
        geom=g[key]
        for item in ("aa","ab","bb","lam","ee"):
            out[key+"_"+item]=geom[item]
        for item in ("le","la","lb"):
            for name,v in zip(KEYS,geom[item]):
                out[key+"_"+item+"_"+name]=v
    for name in ("pure","Q","reference","flag","composition","carry"):
        d=z["contrasts"][name]
        for tag,v in zip(("F","M"),d["coef"]): out[name+"_input_"+tag]=v
        for tag in ("value","direct","raw","residual","rounding"):
            for key,v in zip(KEYS,d[tag]): out[f"{name}_{tag}_{key}"]=v
        if d["parts"] is None: continue
        for tag,part in zip(("fixed","current1","current2","momentum"),d["parts"]):
            for key,v in zip(KEYS,part): out[f"{name}_{tag}_{key}"]=v
        out[name+"_abs_adaptive"]=abs(d["parts"][1][7]+d["parts"][2][7])+abs(d["parts"][3][7])
        out[name+"_abs_residual"]=abs(d["residual"][7])
    out["normalized_reference"]=out["reference_raw_eval_y"]/out["reference_input_F"]
    chunks=z["branches"]
    if "chunk4" in chunks["M"]:
        for tag,high,low in [("pure","M","minusM"),("Q","M","H"),("reference","FA","FB"),
                             ("flag","F"+chunks["minusF"]["arm"],"minusF"),
                             ("composition","FM","FMminus")]:
            alt=np.subtract(chunks[high]["chunk4"],chunks[low]["chunk4"])
            for j,metric in enumerate(("x","y","m")):
                out[tag+"_chunk4_"+metric]=alt[j]
                out[tag+"_batch_difference_"+metric]=out[tag+"_value_eval_"+metric]-alt[j]
    return out


def summary(x,idx):
    a=np.asarray(x,dtype=float)
    assert a.shape==(20,) and np.isfinite(a).all()
    lo,hi=np.quantile(a[idx].mean(1),[.025,.975])
    loo=(a.sum()-a)/19
    return dict(mean=a.mean(),lo=lo,hi=hi,median=np.median(a),pos=int((a>0).sum()),
                neg=int((a<0).sum()),ties=int((a==0).sum()),loo_min=loo.min(),loo_max=loo.max())


def ratio(x,y,idx):
    num=x[idx].mean(1)
    den=y[idx].mean(1)
    valid=den!=0
    lo,hi=np.quantile(num[valid]/den[valid],[.025,.975]) if valid.any() else (None,None)
    m=summary(y,idx)
    subx=x.sum()-x
    suby=y.sum()-y
    sub=subx[suby!=0]/suby[suby!=0]
    return dict(numerator=summary(x,idx),denominator=m,estimate=x.mean()/y.mean() if y.mean()!=0 else None,
                lo=lo,hi=hi,negative=int((den<0).sum()),undefined=int((den==0).sum()),
                unstable=bool(m["lo"]<=0<=m["hi"]),loo_min=sub.min() if sub.size else None,
                loo_max=sub.max() if sub.size else None)


def predictions(dataset,idx):
    # Dataset shape is block by task-arm by landmark. Retain A only.
    def v(name,i):
        return np.array([np.mean([s[name] for s in b[i]]) for b in dataset])
    result={}
    for name,num,den,cut in (("R","fixed_le_eval_y","fixed_ee",.70),
                              ("raw_R","raw_le_eval_y","raw_ee",.70),
                              ("Q","Q_value_eval_y","Q_value_local_y",.80)):
        x,y=v(num,0),v(den,0)
        a,b=v(num,2),v(den,2)
        original=ratio(x,y,idx)
        copy=ratio(a,b,idx)
        ok=bool(y.mean()>0 and b.mean()>0)
        if name!="Q":
            ok &= all(row[den.split("_")[0]+"_aa"]>0 for block in dataset
                      for j in (0,2) for row in block[j])
        item=dict(max=original,copy=copy,positive_denominators=ok)
        if ok:
            xp,yp,ap,bp=[z[idx].mean(1) for z in (x,y,a,b)]
            use=(yp!=0)&(bp!=0)
            item.update(margin=cut*original["estimate"]-copy["estimate"],
                        margin_ci=np.quantile(cut*xp[use]/yp[use]-ap[use]/bp[use],[.025,.975]).tolist(),
                        paired_ci=np.quantile(xp[use]/yp[use]-ap[use]/bp[use],[.025,.975]).tolist())
        if name!="raw_R": item["pass"]=bool(ok and original["estimate"]>0 and item["margin"]>0)
        result[name]=item
    geom=v("reference_fixed_eval_y",0)
    mag=v("reference_abs_adaptive",0)
    remain=v("reference_abs_residual",0)
    result["penalty"]=dict(fixed=summary(geom,idx),adaptive=summary(mag,idx),
                           residual=summary(remain,idx),margin=summary(mag-remain,idx),
                           **{"pass":bool(geom.mean()>0 and mag.mean()>remain.mean())})
    for label,field,cut in (("local","raw_bb",.85),("absolute","pure_value_eval_y",.75)):
        x,y=v(field,0),v(field,2)
        result[label]=dict(max=summary(x,idx),copy=summary(y,idx),margin=summary(cut*x-y,idx),
                           **{"pass":bool(cut*x.mean()>y.mean() and
                               (label=="local" or min(x.mean(),y.mean())>0))})
    return result
