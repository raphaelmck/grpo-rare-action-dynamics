from model import *
from reduce import B
a=np.genfromtxt('search.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
a=a[a['endpoint']=='hit']
for i in np.unique(a['id']):
 v=a[a['id']==i]
 j=v['gap'].argmax()
 z=v[j]
 if z['gap']<.31 or z['lam']<1.01:continue
 f=[local(*[z[q] for q in 'rho b A lam C eta dF dM G mode'.split()],arm,B) for arm in [0,1]]
 p=inner(*[z[q] for q in 'rho b A lam C eta'.split()],B)
 print('%4d %5g %6g %4g %d %.3f %7d gap %.2f inner %.2f local %.2f at %.0f %.0f'%(i,z['rho'],z['b'],z['lam'],z['C'],z['eta'],z['N'],z['gap'],p[0,j]-p[1,j],f[0][-1][j]-f[1][-1][j],f[0][0],f[1][0]))
