"""Finite budgets, atom at infinity, and the shrinking-step correction."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analyze import cdf,clock,center,ndtr
a=np.genfromtxt('outer.csv',names=True,delimiter=',')
b=np.genfromtxt('inner.csv',names=True,delimiter=',')
fig,axes=plt.subplots(1,3,figsize=(13.5,3.8),layout='constrained')
colors=['#105476','#bd5029','#09786c','#743d77']
for ax,heading in zip(axes,['A   Threshold crossing by budget','B   Eventual establishment','C   Balanced race, finite budget']):
    ax.set_title(heading,loc='left',size=12,weight='bold',pad=10)
    ax.spines[['right','top']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dfe6ea',linewidth=.6)
    ax.set_ylim(0,1.025)
    ax.set_yticks(np.arange(6)/5)
ax=axes[0]
grid=np.linspace(0,1.2,300)
for c,col in zip([-4,0,2,4],colors):
    sam=a[(a['G']==2)&(a['rho']==.00125)&(a['step']==1)&(a['c']==c)]['w']
    ax.plot(grid,cdf(clock(grid,c),1),color=col,lw=2,label='c = '+str(c))
    ax.scatter(grid[::20],(sam[:,None]<=grid[None,::20]).mean(0),facecolor='white',edgecolor=col,s=20,zorder=3)
ax.set(xlabel=r'Scaled log budget  $\rho\log(1+t)$',ylabel='Probability',xlim=(0,1.2))
ax.legend(ncol=2,frameon=False,loc='lower right',fontsize=8)
ax=axes[1]
for u,col in zip([1.,.25],colors):
    grid=np.linspace(.05,7,300)
    ax.plot(grid,cdf(1/grid,u),color=col,label='Lone F jump = '+str(u))
    for c in [2,4,6]:
        sam=a[(a['G']==2)&(a['rho']==.00125)&(a['step']==u)&(a['c']==c)]['event']
        ax.errorbar(c,sam.mean(),yerr=1.96*sam.std()/np.sqrt(len(sam)),color=col,marker='o',ms=5,mfc='white',capsize=3)
ax.axvline(4,ls=':',color='#52687a',lw=1)
ax.set(xlabel=r'Coupling offset  $c=(\lambda-1)/\rho$',xlim=(0,7))
ax.legend(loc='lower left',frameon=False,fontsize=8)
ax=axes[2]
co=np.genfromtxt('contrast.csv',names=True,delimiter=',')
r=.0125
pred=ndtr(np.array([(center(r,4/(1+4*r))-1)/(np.sqrt(2)*r),0])-.25)
obs=co['events']/co['reps']
for j in range(2):
    ax.bar(j,obs[j],width=.48,color=colors[j],alpha=.84)
    ax.errorbar(j,obs[j],yerr=1.96*np.sqrt(obs[j]*(1-obs[j])/2048),capsize=4,color='#243347')
    ax.hlines(pred[j],j-.32,j+.32,colors='black',linestyles='--')
    ax.text(j,obs[j]+.06,'%.1f%%'%(100*obs[j]),ha='center',weight='bold')
ax.set(xticks=[0,1],xticklabels=['Full groups','Drop F,M update'],xlabel='Dashed lines show predictions',xlim=(-.6,1.6))
fig.savefig('transition.png',dpi=145)
