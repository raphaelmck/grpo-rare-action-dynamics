from itertools import permutations
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import extract, tasks
exclude={''.join(sorted(x)) for x in ('490','370','934','698')}
orig=[x for x in tasks.panel(120,3,736241) if ''.join(sorted(x)) not in exclude]
assert len(orig)==116 and len(set(''.join(sorted(x)) for x in orig))==116
def alt(x):
    y=''.join(sorted(x))
    return next(s for s in map(''.join,permutations(y)) if s not in {x,y,y[::-1]})
xs=orig+[alt(x) for x in orig[:64]]
extract.panel=lambda *args:xs
out=Path('private/cache')
out.mkdir(exist_ok=False)
extract.run(SimpleNamespace(threads=1,model=Path('../../../local-inputs/measure1-preserved/Qwen3-1.7B'),device='cpu',tasks=['sort'],count=len(xs),length=3,seed=736241,full=True,out=out))
