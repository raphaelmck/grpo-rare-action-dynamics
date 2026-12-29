"""Generate the descriptive sorting figure from aggregate outputs only."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def rows(name):
    with (Path("results")/(name+".csv")).open() as f:
        return list(csv.DictReader(f))

def main():
    loc=rows("local")
    threads=rows("contrasts")
    folds=[x for x in rows("folds") if x["task"]=="sort"]
    labels=[x["excluded"] for x in folds]
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.8))
    fig.subplots_adjust(left=.07,right=.97,bottom=.24,top=.75,wspace=.50)
    fg="#142d43"
    pos="#0e786c"
    neg="#b04027"
    fig.text(.028,.90,"Sorting  /  Effect of restoring reference mass to rejected sequences",
             fontsize=15,weight="bold",color=fg)
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(length=0,labelsize=9,pad=6,colors=fg)
        ax.grid(axis="y",alpha=.22)
        ax.set_axisbelow(True)
        ax.axhline(0,color=fg,lw=.9)
    for ax,name in zip(axes,["Initial response on same input","Held-out effect by seed","Held-out effect by input"]):
        ax.set_title(name,fontsize=11,color=fg,pad=12,weight="bold")
    a,b,c=axes
    vals=[float(r["MH"]) for r in loc if r["task"]=="sort" and r["features"]=="64"
           and r["depth"]=="all" and r["train"]==r["test"]]
    a.bar(labels,vals,color=pos,width=.64)
    a.set_ylabel("log(M/H) slope per SGD unit",fontsize=9)
    a.set_ylim(0,.17)
    chosen=[r for r in threads if r["task"]=="sort" and r["panel"]=="held"
             and r["pair"]=="A0-P0" and r["metric"]=="MH"]
    time=[int(r["step"]) for r in chosen]
    by_seed=np.array([list(map(float,r["by_seed"].split())) for r in chosen])
    b.plot(time,by_seed,color="#9baabc",linewidth=1.1,marker=".",ms=5)
    b.plot(time,by_seed.mean(1),color=neg,linewidth=2,marker="o",ms=4)
    b.set_xticks(time)
    b.set_xlabel("Adam updates",fontsize=9)
    b.set_ylabel("Difference in log(M/H)",fontsize=9)
    c.bar(labels,[100*float(r["A0-P0_M"]) for r in folds],width=.64,color=neg)
    c.set_ylabel("Difference in M (percentage points)",fontsize=9)
    fig.text(.028,.035,"A0 minus P0   •   H is correct and M is accepted but wrong.   Left shows a local derivative. Centre and right use leave-one-out training.",fontsize=9,color=fg)
    fig.savefig("results/sorting.png",dpi=150)
if __name__=="__main__":
    main()
