"""Static scientific figure. Run after rarity_analysis.py."""
import tempfile,os
with tempfile.TemporaryDirectory() as cache:
    os.environ['MPLCONFIGDIR']=cache
    import matplotlib as mpl
    mpl.use('Agg'); mpl.rcParams['svg.hashsalt']='rarity20261222'
    import matplotlib.pyplot as plt
    import numpy as np
    from rarity_analysis import root,read
    red,teal,blue,gold='#ab4934','#05726b','#315c9b','#996417'
    mpl.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
        'axes.spines.left':False,'axes.edgecolor':'#ccd4d9','axes.labelcolor':'#475766',
        'ytick.color':'#475766','xtick.color':'#475766','axes.titleweight':'bold',
        'axes.titlelocation':'left','axes.titlepad':11,'axes.titlesize':12,
        'text.color':'#192e41','legend.frameon':False,'legend.fontsize':9})
    summary=read(root/'rarity_summary.csv')
    slopes=read(root/'rarity_slopes.csv')
    fig,ax=plt.subplots(2,2,figsize=(11.6,7.8))
    fig.subplots_adjust(left=.085,right=.976,top=.886,bottom=.115,wspace=.22,hspace=.41)
    fig.text(.028,.949,'Rarity scaling depends on geometry, optimizer and fitted range',fontsize=16,weight='bold')
    def coords(a,n=8):
        a.set_xticks(range(0,n+1,2),['100','400','1,600','6,400','25,600'][:n//2+1])
        a.set_xlim(-.12,n+.14)
        a.tick_params(axis='both',length=0,pad=5)
        a.grid(axis='y',color='#dfe6e9',lw=.65)
        a.set_axisbelow(True)
    def line(a,key,l,label,color,marker,ratio=False):
        data=[x for x in (summary if ratio else slopes) if x['series']==key and float(x['lam'])==l and (ratio or x['window']=='local')]
        def col(name):return np.array([float(x[name]) for x in data])
        x=np.log2(.01/col('rho' if ratio else 'rho_low'))
        divisor=col('target') if ratio else 1.
        y=col('median' if ratio else 'slope')/divisor
        lo,hi=col('lo')/divisor,col('hi')/divisor
        a.fill_between(x,lo,hi,color=color,alpha=.14,lw=0)
        a.plot(x,y,marker=marker,label=label,color=color,lw=1.7,ms=4.8)
    a=ax[0,0];coords(a)
    for l,name,color,mark in [(1/3,'⅓',blue,'o'),(.5,'½',teal,'s'),(.625,'⅝',red,'^')]:
        a.axhline(1/(1-l),ls=':',lw=1,color=color)
        line(a,'zero',l,'λ = '+name,color,mark)
    a.set_title('A   Geometry sets the zero-penalty power')
    a.set_ylabel('Adjacent log slope');a.set_ylim(.98,2.85)
    a.legend(loc='lower center',ncol=3,handlelength=1.4)
    a=ax[0,1];coords(a)
    a.axhline(1,ls=':',color='k',lw=.9)
    for name,color,mark,t in [('zero',teal,'s','0'),('pos',blue,'o','0.1'),('weak',gold,'^','10ρ')]:
        line(a,name,.5,'κ = '+t,color,mark,True)
    a.set_title('B   Finite-rarity errors can have opposite signs')
    a.set_ylabel('Median time / asymptotic time');a.set_ylim(.36,1.94)
    a.legend(ncol=3,loc='upper right',handlelength=1.4,columnspacing=1.1)
    for a,z,title in zip(ax[1],['z','p'],['C   Zero penalty','D   Fixed penalty of 0.1']):
        coords(a,6)
        a.axhline(2 if z=='z' else 1,ls=':',color='#526271',lw=1)
        for key,label,color,mark in [('sgd','SGD',teal,'s'),('main2','Adam',blue,'o'),('main3','AdamW',red,'^')]:
            line(a,key+z,.5,label,color,mark)
        a.set_title(title+'  ·  identical step 0.015')
        a.set_xlabel('Inverse rarity at rarer endpoint')
        a.set_ylabel('Adjacent log slope')
        a.set_ylim((.45,3.55) if z=='z' else (.3,1.57))
        a.legend(ncol=3,loc='upper left' if z=='z' else 'upper right',handlelength=1.4,columnspacing=1.1)
    fig.text(.035,.024,'Horizontal axis uses inverse rarity (1/ρ). Shading gives pointwise 95% path-bootstrap intervals. Dotted lines mark SGD predictions.',fontsize=9,color='#475766')
    fig.savefig(root/'rarity_validation.png',dpi=165)
    fig.savefig(root/'rarity_validation.svg',metadata={'Date':None})
