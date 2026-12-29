"""Descriptive arm-level checks and figure for the completed measurement study."""
import csv
import gzip
import json
import tarfile
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from summarize_measure import ROOT,SEED,KEYS,CELLS,dump,matrices
from measure_math import N
from measure_checks import rows
from measure_estimators import summary

OUT=ROOT/"narval-measure1"


def export():
    idx=np.random.default_rng(SEED).integers(0,20,(100000,20))
    parent=rows(OUT/"parent_inputs.csv")
    marks=rows(OUT/"landmarks.csv")
    totals=rows(OUT/"totals.csv")
    fields=("draws","single","multi","mixed","both","rM","rF","gM","gF","real_M","sampled_M","sampled_F")
    times=[]
    for key in fields:
        grid=np.array([float(r[key]) for r in parent]).reshape(20,4,600)
        for t in range(3):
            u=grid[:,:,200*t:200*t+200].sum(2)
            for name,a in zip(("max","copy"),(0,2)):
                times.append(dict(task=name,field=key,end=200*(t+1),A=u[:,a].mean(),B=u[:,a+1].mean(),
                                  **summary(u[:,a]-u[:,a+1],idx)))
    dump(OUT,"full_input_time",times)
    projected=[]
    for i in range(80):
        cell=marks[3*i:3*i+3]
        def vals(name):
            return np.array([float(r[name]) for r in cell])
        row={}
        for tag in ("fixed","raw"):
            for pool in ("eval","train"):
                component=vals(tag+"_lam")*vals(tag+"_la_"+pool+"_y")
                orthogonal=vals(tag+"_le_"+pool+"_y")
                total=vals(tag+"_lb_"+pool+"_y")
                np.testing.assert_allclose(component+orthogonal,total,rtol=1.e-10)
                row[tag+"_"+pool+"_aligned"]=component.mean()
                row[tag+"_"+pool+"_residual"]=orthogonal.mean()
                row[tag+"_"+pool+"_total"]=total.mean()
        for tag in ("pure","reference","Q","flag","composition"):
            row[tag+"_net_correction"]=(vals(tag+"_direct_eval_y")-vals(tag+"_fixed_eval_y")).mean()
        row["reference_to_total"]=float(totals[i]["delta_eval_y"])
        projected.append(row)
    dump(OUT,"geometry_split",matrices(projected,list(projected[0]),idx))
    with tarfile.open(OUT/"measure.tar","r:") as tar, gzip.open(OUT/"branches.csv.gz","wt") as f:
        writer=csv.writer(f)
        writer.writerow(["index","step","prompt","branch","group","mode","reference","actual_order","p_count",
                         "quadrature_weight","rF","rM","kF","kM","gF","gM","readout","pre","post","change",
                         "shadow","step_rounding","reconstruction_error","snapshot"])
        for mem in tar:
            if "/probe-" not in mem.name:continue
            z=json.loads(gzip.decompress(tar.extractfile(mem).read()))
            for name,b in z["branches"].items():
                for j,key in enumerate(KEYS):
                    a=b["post"][j]
                    v=z["pre"][j]
                    writer.writerow([mem.name.split("/")[1],z["t"],z["prompt"],name,
                                    "".join(map(str,N[b["n"]])),b["mode"],b["arm"],b["actual"],b["weight"],
                                    z.get("weights",{}).get(str(b["n"]),""),*b["reward"],*b["kl"],*b["coef"],
                                    key,v,a,a-v,*[b[k][j] if k in b else "" for k in
                                               ("proj","step_proj_err","recon_proj_err")],z["snapshot"]])


def draw():
    def table(name):
        return {(r["field"],r["comparison"]):r for r in rows(OUT/(name+".csv"))}
    g,l,t=[table(n) for n in ("geometry_split","landmark_stats","total_stats")]
    fig,axes=plt.subplots(1,3,figsize=(13.6,4.3),gridspec_kw={"width_ratios":[1,1.1,1.08]})
    colors=["#136d75","#be551f"]
    def pair(ax,data,names,labels,title,unit,tags=("maxA","copyA"),factor=1):
        for i,name in enumerate(names):
            for j,tag in enumerate(tags):
                d=data[name,tag]
                mean,lo,hi=[float(d[k])*factor for k in ("mean","lo","hi")]
                x=i+(j-.5)*.24
                ax.errorbar(x,mean,yerr=[[mean-lo],[hi-mean]],fmt="o",ms=7,color=colors[j],
                            elinewidth=1.8,capsize=3,mew=1.4)
        ax.set(xticks=range(len(names)),xticklabels=labels,xlim=(-.45,len(names)-.55),ylabel=unit)
        ax.set_title(title,loc="left",weight="bold",fontsize=11,pad=13)
        ax.grid(axis="y",alpha=.16)
        ax.axhline(0,color="#657582",lw=.85)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(axis="x",length=0,pad=9,labelsize=9)
    pair(axes[0],g,["fixed_eval_"+n for n in ("residual","aligned","total")],
         ["Residual","Aligned\nwith F","Full"],"A   Held-out gradient product","Adam metric (thousands)",factor=.001)
    pair(axes[1],l,["pure_value_"+s+"_y" for s in ("local","train","eval")],
         ["Source","Other\ntraining","Held out"],"B   One miss reward, same group","Change in miss log odds")
    pair(axes[2],t,["real_I_eval_y","real_B_eval_y","delta_eval_y"],
         ["Miss\nreward","Remaining\ndrift","Observed\nprogress"],"C   Original − reduced reference","Cumulative held-out log odds gap",("maxA-maxB","copyA-copyB"))
    fig.legend(handles=[Line2D([],[],ls="",marker="o",color=c,label=k) for c,k in zip(colors,["Maximum number","Copy"])],
               loc="upper center",ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.895),w_pad=2)
    fig.savefig(OUT/"responses.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    export()
    draw()
