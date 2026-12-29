"""Reproducible plots from published CSV only."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import csv
R=Path('results')
def read(name):return list(csv.DictReader((R/name).open()))
blue='#20558a'; red='#b64427'; green='#10786c'; purple='#73529e'; ink='#192f45'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'text.color':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink})
def extract(table,**kwargs):
    rows=[r for r in table if all(r[k]==str(v) for k,v in kwargs.items())]
    return np.array([[float(r[k]) for k in ('t','delta','low','high')] for r in rows]).T
def line(ax,table,tag,color,**kwargs):
    t,y,lo,hi=extract(table,panel='test',**kwargs)
    ax.plot(t,y,'o-',label=tag,color=color,ms=4)
    ax.fill_between(t,lo,hi,alpha=.12,color=color,lw=0)
def setup(ax,title,xlabel='Training update'):
    ax.axhline(0,color='#87929e',lw=.8,zorder=-1)
    ax.tick_params(length=0)
    ax.set_title(title,loc='left',fontweight='bold',pad=10,fontsize=12)
    ax.set_xlabel(xlabel)
    ax.set_xticks([0,10,25,50,75,100])
    ax.set_xlim(-2,102)

def picture():
    fig,axes=plt.subplots(2,2,figsize=(11.6,7.8))
    fig.subplots_adjust(hspace=.78,wspace=.25,top=.85,bottom=.17,left=.08,right=.97)
    fig.text(.055,.944,'When does the original reference preserve accepted errors?',fontsize=18,weight='bold')
    fig.text(.055,.902,'Held-out three-digit sorting   /   Original minus proportional reference   /   Frozen Qwen backbone',fontsize=11)
    table=read('contrasts.csv'); exp=read('sensitivity.csv')
    a,b,c,d=axes.ravel()
    setup(a,'A   Mean within-prompt log(M/H) difference')
    setup(b,'B   Accepted errors, percentage points')
    for ax,metric in [(a,'MH'),(b,'M_pp')]:
        for name,tag,color in [('matched','Letters, matched start',green),('three','Letters',blue),('ar','Generated digits',red)]:
            line(ax,table,tag,color,kind=name,group='rep',measure=metric)
    fig.legend(*a.get_legend_handles_labels(),frameon=False,loc='center',bbox_to_anchor=(.5,.505),ncol=3,fontsize=9)
    setup(c,'C   Tied errors, log(M/H) difference')
    for name,color in [('geometric',green),('free',blue),('arithmetic',red)]:
        line(c,exp,name.capitalize(),color,condition=name,group='neutral',measure='MH')
    fig.legend(*c.get_legend_handles_labels(),frameon=False,loc='center',bbox_to_anchor=(.5,.088),ncol=3,fontsize=9)
    setup(d,'D   Log(M/H) at update 100 by split','Shuffled split of the same 116 targets')
    d.set_xticks(np.arange(1,7));d.set_xlim(.55,6.45)
    for name,col,off in [('geometric',green,-.17),('free',blue,0),('arithmetic',red,.17)]:
        for i in range(6):
            _,y,l,h=extract(exp,panel='test',t=100,condition=name,group=f'split{i}',measure='MH')[:,0]
            d.errorbar([i+1+off],[y],yerr=[[y-l],[h-y]],color=col,fmt='o',ms=4,capsize=2,lw=1)
    fig.text(.055,.047,'Bands and bars show pointwise 95% paired bootstrap intervals over streams. A–B use 480 pairs, C uses 240, D uses 60 per split.',fontsize=9)
    fig.text(.055,.023,'C–D use the same generator. The geometric and arithmetic controls hold the proportions of the 219 wrong answers fixed.',fontsize=9)
    fig.savefig(R/'sorting.png',dpi=180)
    fig.savefig('private/preview.png',dpi=95)
if __name__=='__main__':picture()
