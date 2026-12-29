"""Generate independent simulation cells. Paired Adam/AdamW use a shared stream."""
import math
from pathlib import Path
import tempfile, subprocess, sys
import csv
root=Path(__file__).resolve().parent
cols=['id','rho','lam','k','eta','mode','cap','n','stream','series','i']
cells=[]
def add(ser,i,l,k,mode,n,rate=None,stream=None):
    idx=len(cells)
    rho=.01/2**i
    base=.08*(math.log(100)/math.log(1/rho))**2
    eta=base if rate is None else base/2 if rate=='half' else rate
    cap=10**15 if not k and mode==0 else 200_000_000
    cells.append(dict(zip(cols,[idx,rho,l,k,eta,mode,cap,n,idx if stream is None else stream,ser,i])))

for i in range(9):
    for l in [1/3,.5,.625]:
        add('zero',i,l,0.,0,512)
        if l==.5 or i<=6: add('pos',i,l,.1,0,256)
    if i<=6:
        add('weak',i,.5,10*(.01/2**i),0,192)
        for k in [0.,.1]:
            label='p' if k else 'z'
            add('half'+label,i,.5,k,0,192,'half')
            add('sgd'+label,i,.5,k,0,256,.015)
            for tag,rate in [('main',.015),('low',.0075)]:
                stream=len(cells)
                for mode in [2,3]:
                    add(tag+str(mode)+label,i,.5,k,mode,256,rate,stream)
for i in [4,5]:
    for j in [2,3,4,5]:
        add('K'+str(j),i,.5,10**j*(.01/2**i)**2,0,192)

# Exactly matched declining step schedule across optimizers, and direct-draw checks.
for i in range(7):
    for k in [0.,.1]:
        stream=len(cells)
        for mode in [0,2,3]:
            # SGD has an independent stream. Adaptive methods share eight uniforms per step.
            add('dec'+str(mode)+('p' if k else 'z'),i,.5,k,mode,192,
                .015*(math.log(100)/math.log(100*2**i))**2,stream+(mode>0))
for k in [0.,.1]:
    for mode in [0,1]:
        add('check'+str(mode)+('p' if k else 'z'),1,.5,k,mode,2048,.05)
# Complete the fixed-penalty geometry and weak-penalty tails at matched levels.
for i in [7,8]:
    for l in [1/3,.625]:
        add('pos',i,l,.1,0,256)
    add('weak',i,.5,10*(.01/2**i),0,192)
def simulate(threads=6):
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'rarity'
        subprocess.run(['c++','-std=c++17','-pthread','-O3','-Wall','-Wextra',root/'rarity_paths.cpp','-o',exe],check=True)
        args=''.join(' '.join(str(c[x]) for x in cols[:9])+'\n' for c in cells)
        out=subprocess.check_output([exe,str(threads)],input=args,text=True)
    assert len(out.splitlines())==sum(c['n'] for c in cells)
    with (root/'rarity_cells.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=cols,lineterminator='\n')
        writer.writeheader()
        writer.writerows(cells)
    (root/'rarity_draws.txt').write_text('id rep first time event\n'+out)
if __name__=='__main__': simulate(int(sys.argv[1]) if len(sys.argv)>1 else 6)
