"""Generate a descriptive figure using the frozen estimates table, with no refits."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

def plot(root):
    with (root/'estimates.csv').open() as f:
        rows={(r['contrast'],r['metric'],int(r['update'])):r for r in csv.DictReader(f) if r['panel']=='test'}
    def read(name,metric,t=100):
        r=rows[name,metric,t]
        return [float(r[k]) for k in ('mean','lower','upper')]
    ink='#15304a'
    blue='#255c98'
    teal='#04746b'
    rust='#bc5025'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.bottom':False,'axes.spines.left':False,'text.color':ink,'axes.labelcolor':ink,
        'xtick.color':ink,'ytick.color':ink,'axes.titlecolor':ink})
    fig,ax=plt.subplots(2,2,figsize=(12,8.2))
    fig.subplots_adjust(left=.147,right=.968,top=.836,bottom=.18,hspace=.63,wspace=.31)
    fig.text(.046,.943,'What changes when attention adapts?',fontsize=19,weight='bold')
    fig.text(.046,.901,'Three-digit sorting    /    Original minus proportional reference    /    30 paired training streams    /    52 unseen inputs',fontsize=11)
    times=[0,1,10,25,50,100]
    for i,(tag,label) in enumerate([('ar_head','Frozen backbone + residual head'),('ar_lora','Live attention LoRA')]):
        a=ax[0,i]
        a.set_title(label,loc='left',fontweight='bold',pad=10,fontsize=12)
        a.axhline(0,color='#8696a6',lw=.8,zorder=-2)
        for k,m,color in [('MH','Aggregate log(M/H)',ink),('L','Initial-weight term',blue),('C','Redistribution',rust)]:
            y,l,h=np.array([read(tag,k,t) for t in times]).T
            a.fill_between(times,l,h,color=color,alpha=.09,lw=0)
            a.plot(times,y,color=color,lw=1.8,marker='o',ms=4,label=m)
        a.set_xticks([0,10,25,50,75,100])
        a.set_xlabel('Training update')
        a.tick_params(length=0)
        a.set_ylabel('Generated digits, log units' if i==0 else '')
    low,high=zip(*(a.get_ylim() for a in ax[0]))
    for a in ax[0]:a.set_ylim(min(low),max(high))
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.55,.517),frameon=False,ncol=3)
    methods=['ar_head','ar_lora','three_head','three_lora','interaction']
    labels=['Digits · head','Digits · LoRA','Letters · head','Letters · LoRA','Interaction']
    for j,(k,title) in enumerate([('MH','Log(M/H) difference at update 100'),('M_pp','Accepted-error difference in percentage points')]):
        a=ax[1,j]
        a.set_title(title,loc='left',fontweight='bold',pad=12,fontsize=12)
        a.axvline(0,color='#8696a6',lw=.9,zorder=-2)
        pos=[4.2,3.2,2.2,1.2,0]
        for tag,y in zip(methods,pos):
            q,l,h=read(tag,k)
            c=ink if tag=='interaction' else (teal if tag.endswith('lora') else blue)
            a.errorbar(q,y,xerr=[[q-l],[h-q]],fmt='D' if tag=='interaction' else 'o',ms=5,capsize=3,color=c)
        a.set_yticks(pos,labels if j==0 else [])
        a.set_ylim(-.5,4.7)
        a.axhline(.6,lw=.7,color='#d1dae0')
        a.xaxis.set_major_locator(MaxNLocator(6))
        a.tick_params(length=0,pad=6)
        a.grid(axis='x',color='#d9e2e8',lw=.5)
        a.set_axisbelow(True)
    fig.text(.046,.077,'Shading and bars show pointwise 95% paired t intervals. Positive values mean higher odds or incidence under the original reference.',fontsize=9)
    fig.text(.046,.047,'The interaction compares the LoRA minus head contrast for generated digits with the corresponding contrast for letters.',fontsize=9)
    fig.savefig(root/'comparison.png',dpi=180)
    fig.savefig('private/figure-preview.png',dpi=90)
if __name__=='__main__':plot(Path('results'))
