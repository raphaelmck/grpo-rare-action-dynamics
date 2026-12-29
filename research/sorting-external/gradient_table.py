from summarize import save,D
import numpy as np
rows=[]
for kind in ['ar','three']:
    table=np.load(D/f'initial-{kind}-816001.npy')
    for s in range(8):
        for j in range(16):
            rows.append(dict(kind=kind,source=s,target=j if j<8 else j+56,MH=table[j,0,s],M=table[j,1,s],F=table[j,2,s]))
save('live-slopes.csv',rows)
