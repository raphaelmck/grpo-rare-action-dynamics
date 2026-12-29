"""Visualize frozen displacements and paired uncertainty. No forecast scores."""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

def figure(root):
    def load(name):
        with (root/name).open() as f: return list(csv.DictReader(f))
    points=load('precision_points.csv')
    means=load('precision_means.csv')
    colors=['#006965','#b14a16']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#c3cad0','axes.labelcolor':'#303e4d','text.color':'#192e40',
        'xtick.color':'#3e5164','ytick.color':'#3e5164','axes.titleweight':'bold'})
    fig,ax=plt.subplots(2,3,figsize=(12,7.3),gridspec_kw={'width_ratios':[1,1,1.14]})
    fig.subplots_adjust(left=.085,right=.973,bottom=.115,top=.81,hspace=.49,wspace=.43)
    fig.text(.045,.94,'One-step responses at the same parameter displacements',size=17,weight='bold')
    fig.text(.045,.895,'Original reference histories   /   20 paired seeds × 3 landmarks per task   /   held-out mean log(M/H)',size=11)
    for i,(tag,label) in enumerate([('pure','Miss reward'),('reference','Reference allocation')]):
        v=[r for r in points if r['probe']==tag and r['metric']=='y' and r['cell'].endswith('A')]
        assert len(v)==120 and all(r['fp32'] for r in v)
        for j,(proj,fwd,name) in enumerate([('projected','full','Production BF16'),('fp_grad','fp32','FP32 evaluation')]):
            a=ax[i,j]
            xx=np.array([float(r[proj]) for r in v])
            yy=np.array([float(r[fwd]) for r in v])
            limits=[min(0,xx.min(),yy.min()),max(xx.max(),yy.max())]
            pad=.07*(limits[1]-limits[0])
            limits=[limits[0]-pad,limits[1]+pad]
            a.plot(limits,limits,ls='--',color='#6f7683',lw=1,zorder=1)
            for k,task in enumerate(('maxA','copyA')):
                m=np.array([r['cell']==task for r in v])
                a.scatter(xx[m],yy[m],s=22,color=colors[k],alpha=.68,edgecolor='white',linewidth=.3,zorder=2)
            a.set(xlim=limits,ylim=limits,xlabel='Directional prediction',ylabel='Forward response')
            a.xaxis.set_major_locator(MaxNLocator(4))
            a.yaxis.set_major_locator(MaxNLocator(5))
            a.set_title(name,loc='left',size=11)
            a.text(.03,.94,'MAE %.2g'%np.mean(abs(yy-xx)),transform=a.transAxes,va='top',size=9)
            a.grid(alpha=.12)
        a=ax[i,2]
        a.set_title('Number minus copy',loc='left',size=11)
        a.axvline(0,color='#9da6b1',lw=1)
        for j,method in enumerate(('full','four','fp32','fp_grad')):
            r,=[r for r in means if r['task']=='max-copy' and r['arm']=='A' and r['probe']==tag
                and r['metric']=='y' and r['method']==method]
            low,high,mid=[float(r[k]) for k in ('lo','hi','mean')]
            c='#163650' if j==2 else '#647d90'
            a.plot([low,high],[j,j],lw=2,color=c)
            a.scatter(mid,j,s=45,color=c,zorder=3)
        a.set_yticks(range(4),['BF16 · 128','BF16 · 4','FP32 · 16','FP32 linear'])
        a.set_ylim(3.55,-.55)
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.set_xlabel('Paired gap and 95% interval')
        a.grid(axis='x',alpha=.14)
        fig.text(.018,.68-i*.416,label,rotation=90,ha='center',va='center',weight='bold',size=12)
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=l) for c,l in zip(colors,['Number','Copy'])],
               loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(.98,.97))
    fig.text(.045,.025,'Dashed lines show agreement. Axis ranges vary by panel. Intervals resample whole seed blocks.',size=9)
    fig.savefig(root/'precision.png',dpi=180)
    plt.close(fig)
if __name__=='__main__': figure(Path(sys.argv[1]))
