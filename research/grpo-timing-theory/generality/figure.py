"""Generate the three checks from the stored path tables."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#263544','axes.edgecolor':'#a2acb4','svg.hashsalt':'clock'})
x=np.genfromtxt('paths.csv',dtype=None,encoding='utf8',delimiter=',',names=True)
a=np.genfromtxt('critical.csv',names=True,delimiter=',')
fig,axes=plt.subplots(1,3,figsize=(13.2,3.8),layout='constrained')
colors=['#006a7a','#b64b1e','#684ea0']
for ax,kind,title in zip(axes,['K','Nonlinear'],['A   Independent logits','B   Identical initial geometry']):
    ax.set_title(title,loc='left',size=12,weight='bold',pad=10)
    for col,l in zip(colors,np.unique(x['lambda'][x['kind']==kind])):
        q=x[(x['kind']==kind)&(x['lambda']==l)]
        med=[]; lo=[]; hi=[]
        grid=np.arange(3,8)
        for t in grid:
            v=q['confirm'][q['rho']==float('1e-'+str(t))]*.1
            r=np.quantile(v,[.1,.5,.9])
            lo.append(r[0]);med.append(r[1]);hi.append(r[2])
        label=f"{int(q['k'][0])} inferior" if kind=='K' else r'$\lambda_\infty=$'+str(l)
        ax.plot(grid,np.log10(med),'o-',label=label,color=col,ms=4)
        ax.fill_between(grid,np.log10(lo),np.log10(hi),color=col,alpha=.16,lw=0)
    ax.set(xlabel=r'$\log_{10}(1/\rho)$',ylabel=r'$\log_{10}$(rate time to confirmation)',xticks=grid)
    ax.legend(loc='upper left',frameon=False,fontsize=9)
ax=axes[2]
ax.set_title('C   Fixed steps at the boundary',loc='left',size=12,weight='bold',pad=10)
ref=.15*np.random.default_rng(81425).exponential(size=(65536,36))@np.exp(-np.arange(36))
for v,col,sty,lab in [(ref,'#202832','-','Limit law'),
                      (a['scaled_log_time'][(a['G']==8)&(a['rho']==.01)],colors[1],'--','G = 8,  ρ = .01'),
                      (a['scaled_log_time'][(a['G']==8)&(a['rho']==.00015625)],colors[0],':','G = 8,  ρ = 1/6400')]:
    ax.plot(np.sort(v),np.arange(1,len(v)+1)/len(v),sty,color=col,lw=2,label=lab)
ax.set(xlim=(0,.7),ylim=(0,1.02),xlabel=r'$\rho\,\log(1+T)$',ylabel='Cumulative probability')
ax.legend(loc='lower right',frameon=False,fontsize=9)
for ax in axes:
    ax.grid(axis='y',color='#dfe6ea',lw=.6)
    ax.set_axisbelow(True)
fig.savefig('clock.png',dpi=150)
fig.savefig('clock.svg',metadata={'Date':None})
