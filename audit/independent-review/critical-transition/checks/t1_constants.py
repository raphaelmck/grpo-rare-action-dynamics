from theory import *
print('--- G=2 anchors'); M=Model(); print('a,v,c*,sig2',M.a,M.v,M.cstar,M.sig2,'Ib',M.Ib(),'K',M.K(),'(claimed 4, 1/3, -8/3)')
for rho in (.0125,.01):
    c=4/(1+4*rho); s1=4*rho**2; eta=s1/M.a; sd=math.sqrt(M.sig2*eta); l=M.l0(rho,c); lc=Model(control=True).l0(rho,c)
    print(f'rho={rho} c={c:.9f} s1={s1} eta={eta:.8g} l(0)={l:.7f} control l(0)={lc:.10f} logbudget={M.logbudget(rho,c,eta,.25):.6f}')
    print(f'   full exact-centre {norm.cdf((l-1)/sd-.25):.4f}  first order {norm.cdf(4/(3*math.sqrt(2))-.25):.4f}  control {norm.cdf(-.25):.4f}  z_full={(l-1)/sd:.4f}')
print('--- expansion remainder l(0)-c*/c-rho K, over rho^2')
for mod,name in ((M,'G=2'),(Model(G=8),'G=8 SD'),(Model(G=8,normalize=False),'G=8 raw'),(Model(G=4,b=.6,C=1.5),'G=4 b=.6 C=1.5')):
    print(name,'c*',round(mod.cstar,4),'Ib',round(mod.Ib(),5),'K',round(mod.K(),4),[round((mod.l0(r,mod.cstar)-1-r*mod.K())/r**2,3) for r in (.02,.01,.005,.0025,.00125)])
print('--- does the curve separate the deterministic flow? c-root of l(0)=1 vs bisection on forward flow')
def forward(mod,rho,c):
    de,r,d=mod.geom(rho,c)
    def rhs(t,y):
        U,V=y; f,m=mod.pol(U,V,rho,c); al,be=mod.rates(f,m); n=math.hypot(f*al,m*be); return [f*al/n,m*be/n]
    def hit(t,y): return mod.pol(y[0],y[1],rho,c)[1]-.1
    hit.terminal=True; hit.direction=1
    def far(t,y): return math.exp(-d*y[1])-30*math.exp(-de*y[0])   # far above the curve: decided failure
    far.terminal=True; far.direction=1
    o=solve_ivp(rhs,(0,1e5),[0.,0.],events=[hit,far],rtol=1e-10,atol=1e-12,method='LSODA'); return len(o.t_events[0])>0
for mod,name in ((M,'G=2'),(Model(G=8),'G=8 SD'),(Model(G=8,b=.6,rew=(0,-1.,1.)),'G=8 b=.6 gaps 1,1')):
    for rho in (.02,.01):
        cr=brentq(lambda c:mod.l0(rho,c)-1,mod.cstar*.7,mod.cstar*1.3,xtol=1e-11)
        lo,hi=cr*(1-1e-2),cr*(1+1e-2); 
        assert forward(mod,rho,lo) and not forward(mod,rho,hi)
        for _ in range(16):
            mid=(lo+hi)/2
            if forward(mod,rho,mid): lo=mid
            else: hi=mid
        print(name,rho,'root of l(0)=1:',round(cr,8),' flow threshold:',round((lo+hi)/2,8))
