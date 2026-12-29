"""Descriptive rendering for a complete analysis. No score, bin choice or threshold here."""
from pathlib import Path
import numpy as np

def render(report,dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    rows=report["contact_joint"]
    assert [r["block"] for r in rows]==list(range(30))
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    colors=("#146C79","#9F461D")
    for row in rows:
        a,p=row["A"],row["P"]
        if a["tau"] is not None and p["tau"] is not None:
            axes[0].plot([a["fraction"],p["fraction"]],[a["conditional"],p["conditional"]],
                         color="#C9CFD5",lw=.6,zorder=1)
    for h,color in zip(("A","P"),colors):
        active=[r[h] for r in rows if r[h]["tau"] is not None]
        axes[0].scatter([r["fraction"] for r in active],[r["conditional"] for r in active],
                        c=color,alpha=.85,label=f"{h}   {30-len(active)} without contact",
                        marker="o" if h=="A" else "^",s=25,zorder=2)
    axes[0].legend(frameon=False,fontsize=8)
    axes[0].set(xlabel="Fraction remaining, including contact",ylabel="Mean effect from contact onward",
                xlim=(-.035,1.035),title="Contact and subsequent difference")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].xaxis.set_major_formatter(PercentFormatter(1))
    for r in rows:
        x=r["block"]
        y=[r[h]["contribution"] for h in ("A","P")]
        axes[1].plot([x,x],y,color="#B1BBC2",lw=.9,zorder=1)
        for k,m in enumerate(("o","^")):
            axes[1].scatter(x,y[k],color=colors[k],marker=m,s=19,zorder=2)
    axes[1].set(xlabel="Matched block",ylabel="Full-horizon bonus effect",
                title="All 30 blocks, including no contact")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    bins=report["contact_bins"]
    labels=sorted([k[2:] for k in bins if k.startswith("I ")],
                  key=lambda v: 2401 if v=="no contact" else int(v.split("-")[0]))
    assert len(labels)==7
    for j,key in enumerate(labels):
        for i,h in enumerate(("A","P","I")):
            r=bins[h+" "+key]
            if h!="I":
                r=r["full_denominator"]
            lo,hi=r["mean95"]
            pos=j+(i-1)*.22
            color=(*colors,"#29384A")[i]
            axes[2].plot([lo,hi],[pos,pos],lw=1,color=color)
            axes[2].scatter(r["mean"],pos,color=color,marker=("o","^","s")[i],
                            s=17,label=h if j==0 else None)
    axes[2].legend(frameon=False,ncol=3,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.17))
    axes[2].set(yticks=np.arange(7),yticklabels=labels,xlabel="Contribution, denominator 30",
                title="Contact update and contribution")
    axes[2].invert_yaxis()
    axes[2].xaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
    for ax in axes[:2]:
        ax.axhline(0,color="#677584",lw=.65,zorder=0)
    axes[2].axvline(0,color="#677584",lw=.65,zorder=0)
    with Path(dest).open("xb") as f:
        fig.savefig(f,format="pdf",bbox_inches="tight")
    plt.close(fig)
