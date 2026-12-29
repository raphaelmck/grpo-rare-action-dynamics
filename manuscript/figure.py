"""Generate vector figures from released aggregates and saved paired digit readouts."""
import csv, os
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator

os.chdir(Path(__file__).parent)
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','axes.titlesize':9,
    'axes.spines.top':False, 'axes.spines.right':False,'axes.spines.left':False,
    'axes.titleweight':'bold','axes.labelsize':8,'axes.linewidth':.55,
    'xtick.major.size':2,'ytick.major.size':0,'axes.axisbelow':True,
    'axes.edgecolor':'#869298','text.color':'#152b36','pdf.fonttype':42})
blue='#116499'
rust='#ad4819'
teal='#087568'
gray='#555766'
def data(path):
    with open(path, newline='') as f: return list(csv.DictReader(f))
def summary(k):
    return data('evidence/'+k+'.csv')
def save(fig,k):
    fig.savefig('figures/'+k+'.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def dot(ax,y,x,lo,hi,color,mark='o',ms=4):
    ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt=mark,color=color,ms=ms,lw=1.35,
                capsize=2, markeredgewidth=.8,zorder=4)
def chart(ax,labels,title,lims,step):
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.5,-.5)
    ax.set_xlim(lims)
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.grid(axis='x',lw=.45,color='#dae2e4')
    ax.axvline(0,color='#56717e',lw=.8)
    ax.set_title(title,loc='left',pad=7)
fig=plt.figure(figsize=(3.25,2.77))
ax=fig.add_axes([.16,.495,.822,.384])
ax.axvspan(.61,1.39,color='#eaf2f3',lw=0)
ax.grid(axis='y',color='#d9e2e4',lw=.55)
ax.axhline(0,color=gray,lw=.6)
for i,(k,color,marker) in enumerate([('A0-B0',blue,'o'),('A0-P0',rust,'D')]):
    z=[r for r in summary('landmarks') if r['contrast']==k and r['step']!='0']
    x=np.arange(3)+.21*(i-.5)
    y,l,h=np.array([[float(r[j]) for r in z] for j in ('mean','low','high')])
    ax.errorbar(x,y,yerr=[y-l,h-y],fmt=marker,ms=4,color=color,capsize=2,lw=1.2,label=k.replace('-',' − '))
ax.set(xlim=(-.48,2.48),ylim=(-.06,1.84),xticks=range(3),xticklabels=['120','300','600'],yticks=[0,.5,1,1.5],xlabel='Training update',ylabel='Gap in log(M/H)')
ax.get_xticklabels()[1].set_fontweight('bold')
ax.legend(loc='lower center',bbox_to_anchor=(.5,.976),frameon=False,ncol=2,handletextpad=.1,columnspacing=1.5)
low=fig.add_axes([.16,.038,.82,.22])
levels=summary("levels")[1:4]
low.barh([2,1,0],[float(r["M_pct"]) for r in levels],color=[gray,blue,rust],height=.62)
low.set(yticks=[2,1,0],yticklabels=[r["arm"] for r in levels],xticks=[],xlim=(0,.056))
low.spines["bottom"].set_visible(False)
low.set_title("Omission probability at 300",pad=2,fontsize=8)
for i,r in enumerate(levels):low.text(float(r["M_pct"])+.001,2-i,r["M_pct"]+"%",va="center",fontsize=7.6)
save(fig,'landmarks')

fig,axes=plt.subplots(1,2,figsize=(6.75,2.10))
fig.subplots_adjust(left=.143,right=.98,top=.81,bottom=.15,wspace=.14)
rr=summary('contrasts')[:6]
for i,(k,ax,title,xlim,step) in enumerate(zip(['y','mf'],axes,
    ['a   Against correct   Δ log(M/H)','b   Against inversion   Δ log(M/F)'],
    [(-.42,1.48),(-.132,.112)],[.4,.05])):
    labels=[r['contrast'].replace('-',' − ').capitalize() if r['contrast']=='interaction' else r['contrast'].replace('-',' − ') for r in rr]
    chart(ax,labels if i==0 else ['']*6,title,xlim,step)
    ax.axhspan(2.5,4.5,color='#edf4f2',lw=0,zorder=-2)
    for j,r in enumerate(rr):
        dot(ax,j,*[float(r[k+s]) for s in ('','_lo','_hi')],
            [blue,rust,blue,teal,teal,gray][j],['o','D','o','s','s','^'][j])
save(fig,'composition')

fig,(a,b)=plt.subplots(1,2,figsize=(6.75,2.42))
fig.subplots_adjust(left=.178,right=.975,top=.83,bottom=.20,wspace=.51)
panels=summary('panels')
panels=[panels[i] for i in [0,1,2,3,4,7,8]]
chart(a,['Screened','Six orders','Other orders','Always rare','Unfiltered','Both short','Substitution'],'a   Letter choice',(-.08,1.35),.4)
for j,r in enumerate(panels):
    dot(a,j,*[float(r['P'+s]) for s in ('','_lo','_hi')],rust,'D')
paired=data('../research/sorting-transfer-check/paired.csv')
ix=np.random.default_rng(7363456).integers(30,size=(20000,30))
chart(b,['Unseen','Training','Reordered'],'b   Digit generation',(-.61,.39),.2)
for j,k in enumerate(['unseen','training','reordered']):
    dy=np.array([float(r['A0_MH'])-float(r['P0_MH']) for r in paired if r['panel']==k])
    assert len(dy)==30
    print(k,dy.min(),dy.max())
    b.scatter(dy,j+np.random.default_rng(j).uniform(-.26,.26,30),s=8,color='#7b969f',alpha=.67,linewidths=0)
    dot(b,j,dy.mean(),*np.quantile(dy[ix].mean(1),[.025,.975]),rust,'D',4.5)
for ax in [a,b]:ax.set_xlabel('A0 − P0 in log(M/H)')
save(fig,'scope')
