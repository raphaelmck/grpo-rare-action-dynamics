"""Plot full-clock mean curves using only validated collector output."""
import numpy as np
from pathlib import Path
import json


def plot(dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from study import ARMS
    report=json.loads((dest/"analysis.json").read_text())
    colors=["#007c72","#c65422","#274e83","#8d5896","#90720c"]
    styles=["-","-","--","--",":"]
    with np.load(dest/"means.npz") as arr, PdfPages(dest/"curves.pdf") as pdf:
        for title,keys in (("Five arms",ARMS),("Reference differences",("A0-B0","A0-P0","P0-B0","A+-B+")),
                           ("Reward and factorial differences",("A+-A0","B+-B0","reference_mean","bonus_mean","interaction"))):
            for start in range(0,len(arr["metrics"]),6):
                fig,axs=plt.subplots(3,2,figsize=(10,10),sharex=True)
                for k,ax in enumerate(axs.flat,start):
                    if k>=len(arr["metrics"]):
                        ax.axis("off")
                        continue
                    ax.set_title(str(arr["metrics"][k]),loc="left",fontsize=10)
                    ax.grid(alpha=.14)
                    ax.axvline(report["primary_step"],color="0.5",lw=.8,ls=":")
                    if keys!=ARMS:
                        ax.axhline(0,color="0.4",lw=.6)
                    for key,color,ls in zip(keys,colors,styles):
                        ax.plot(arr[key][:,k],label=key,color=color,ls=ls,lw=1.2)
                label="TECHNICAL FIXTURE ONLY" if report["technical"] else "Sorting"
                fig.suptitle(label+"   /   "+title+"   /   means by update")
                fig.legend(*axs[0,0].get_legend_handles_labels(),loc="upper center",ncol=len(keys),
                           bbox_to_anchor=(.5,.95),frameon=False)
                fig.tight_layout(rect=(0,.02,1,.91))
                pdf.savefig(fig)
                plt.close(fig)
