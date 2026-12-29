"""Independent stochastic checks. Compiles sim.cpp into a temporary directory. CPU only."""
import subprocess,tempfile,os,math
import numpy as np
from concurrent.futures import ThreadPoolExecutor
here=os.path.dirname(os.path.abspath(__file__)); d=tempfile.mkdtemp(); exe=d+'/sim'
subprocess.run(['c++','-O3','-std=c++17','-o',exe,here+'/sim.cpp'],check=True)
b=.06807
def run(rho,lam=.5,kap=0.,eta=.05,rew=(0,-1.7,.3),G=8,reps=400,budget=1e15,seed=11,noise=0,norm=1,level=.1,need=20):
    a=[exe,len(rew),G,lam if len(rew)==3 else -9,kap,eta,rho,b,reps,budget,seed,noise,norm,level,need,*rew]
    o=subprocess.run([str(x) for x in a],capture_output=True,text=True,check=True).stdout.split()
    return [float(x) for x in o]        # median hit, mean hit, median confirm, 5%, 95%, #hit, #confirm
def series(name,rhos,pred,**k):
    with ThreadPoolExecutor(6) as ex: R=list(ex.map(lambda r:run(r,**k),rhos))
    M=np.array(R); L=np.log(1/np.array(rhos))
    sl=lambda x:np.round(np.diff(np.log(x))/np.diff(L),3)
    print(f'{name:52s} pred {pred} | median-hit slopes {sl(M[:,0])} | mean slopes {sl(M[:,1])} | q05 {sl(M[:,3])} q95 {sl(M[:,4])} | hit/confirm {M[:,5].astype(int)}/{M[:,6].astype(int)}',flush=True)
    return M
R=[1e-2,3e-3,1e-3,3e-4,1e-4]
print('A. geometry, fixed eta=.05, kappa=0')
for lam in (-.5,0,1/3,.5,.6): series(f'lam={lam:.3f}',R,round(1/(1-lam),3),lam=lam)
print('B. kappa=0, tabular, FIXED eta held as rho->0')
for eta in (.2,1.,3.): series(f'eta={eta}',R,2,eta=eta,need=1)
print('   same, with 20-step confirmation: median confirm / median hit')
for eta in (.2,1.,3.):
    M=series(f'eta={eta} need=20',R[:4],2,eta=eta,budget=1e13); print('      ratio',np.round(M[:,2]/M[:,0],3))
print('C. several tabular competitors: pred n+1')
series('n=2, r=(-1.7,-.6)',R,3,rew=(0,-1.7,-.6,.3)); series('n=3, r=(-1.7,-.6,-1.1)',R[:4],4,rew=(0,-1.7,-.6,-1.1,.3),budget=1e18)
print('D. perturbations of rewards, noise, group size, normalization (tabular)')
series('reward noise sd .3',R,2,noise=.3); series('reward noise sd 1',R,2,noise=1.,budget=1e13)
series('raw advantages',R,2,norm=0); series('G=2',R,2,G=2); series('G=64',R,'2 (1 if G f>>1)',G=64); series('G=512',R[:4],'2 (1 if G f>>1)',G=512)
series('r_F=0 (no suppression)',R,1,rew=(0,0,.3)); series('r_F=.15 (intermediate competitor)',R[:3],2,rew=(0,.15,.3),reps=100)
print('E. kappa=.1, eta decreasing like 1/log^2')
def dec(name,rhos,pred,**k):
    M=np.array([run(r,eta=.05*(math.log(100)/math.log(1/r))**2,**k) for r in rhos]); L=np.log(1/np.array(rhos))
    print(f'{name:40s} pred {pred} | median-hit slopes',np.round(np.diff(np.log(M[:,0]))/np.diff(L),3),'hits',M[:,5],flush=True)
dec('lam=.5 kappa=.1',R,1,kap=.1); dec('lam=.6 kappa=.1',R,1,kap=.1,lam=.6)
dec('n=2 competitors kappa=.1',R[:4],1,kap=.1,rew=(0,-1.7,-.6,.3))
print('F. early/late probabilities at multiples c of rho^-2 (tabular, kappa=0, eta=.05)')
for r in (1e-2,1e-3,1e-4):
    print(r,{c:run(r,budget=c/r**2/.05,reps=2000)[5]/2000 for c in (.001,.002,.004,.006,.01,.03)})
