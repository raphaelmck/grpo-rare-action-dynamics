from itertools import permutations
import numpy as np
from tasks import panel,role

def digits():
    drop = {''.join(sorted(x)) for x in ('490','370','934','698')}
    core = [x for x in panel(120,3,736241) if ''.join(sorted(x)) not in drop]
    def alt(x):
        y=''.join(sorted(x))
        return next(s for s in map(''.join,permutations(y)) if s not in {x,y,y[::-1]})
    return core + list(map(alt,core[:64]))

def choice():
    rng=np.random.default_rng(815020)
    orders=list(permutations(range(3)))
    rows=[]
    for i,x in enumerate(digits()):
        h=sorted(x)
        j=rng.integers(2)
        f=h.copy()
        f[j],f[j+1]=h[j+1],h[j]
        m=h.copy()
        k=rng.integers(3)
        m[k]=h[k+1 if k<2 else 1]
        roles=orders[i%6]
        if i>=116:
            options,roles=rows[i-116]['options'],rows[i-116]['roles']
        else:
            options=['']*3
            for slot,y in zip(roles,[h,f,m]):
                options[slot]=''.join(y)
        assert [role('sort',x,options[v]) for v in roles]==[0,1,2]
        shown='\n'.join(f'{l}. {y}' for l,y in zip('ABC',options))
        content=("Which option sorts these digits in increasing order, using every input digit exactly once?\nInput: "
                 +' '.join(x)+'\n'+shown+'\nReply with just the correct letter.')
        rows.append(dict(x=x,options=options,roles=roles,content=content))
    return rows
