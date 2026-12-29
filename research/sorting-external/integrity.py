"""Cross-arm checks and analysis reconciliation from private records."""
import numpy as np
from summarize import D,R,save
from pathlib import Path
import csv
rows=[]
for phase,stems in [('neutral',[str(i) for i in range(4)]),('flat',['flat0','flat1']),('shuffled',[str(i) for i in range(6)])]:
    for j in stems:
        stem='s' if phase=='shuffled' else ''
        with np.load(D/f'{stem}tied{j}.npz') as g,np.load(D/f'{stem}arith{j}.npz') as a:
            np.testing.assert_equal(g['seeds'],a['seeds'])
            np.testing.assert_equal(g['order'],a['order'])
            np.testing.assert_equal(g['draws'][0],a['draws'][0])
            eq=(g['draws']==a['draws']).all(-1)
            first=np.where(eq.all(0),101,(~eq).argmax(0)+1)
            rows.append(dict(group=phase,chunk=j,n=len(first),second_equal=eq[1].sum(),median_first_distinct=np.median(first),same_through_100=(first==101).sum()))
save('coupling.csv',rows)
def table(name):return list(csv.DictReader((R/name).open()))
def match(name,**kw):
    item,=[a for a in table(name) if all(a[k]==str(v) for k,v in kw.items())]
    return float(item['delta'])
for panel in ['train','test','reordered']:
    for group in ['ctrl','rep','main','small','sgd','flat','center']:
        y=match('contrasts.csv',kind='ar',group=group,t=100,panel=panel,measure='MH')
        x=sum(match('components.csv',group=group,panel=panel,measure=m) for m in ['fixed','mix'])
        assert abs(x-y)<1e-12
for group in ['flat','neutral']:
    for x in ('MH','M_pp','F_pp'):
        kw=dict(group=group,t=100,panel='test',measure=x)
        geo=match('sensitivity.csv',condition='geometric',**kw)
        ar=match('sensitivity.csv',condition='arithmetic',**kw)
        assert abs(geo-ar-match('sensitivity.csv',condition='geo - arith',**kw))<1e-12
for f in D.glob('*.npz'):
    with np.load(f) as data:
        if 'reads' not in data:continue
        p=data['reads']
        assert np.isfinite(p).all() and (p>0).all()
        np.testing.assert_allclose(p.sum(-1),1.,atol=2e-12,rtol=0.)
        np.testing.assert_equal(p[0,:,0],p[0,:,1])
print('All head reads normalized, interventions and component tables agree')
