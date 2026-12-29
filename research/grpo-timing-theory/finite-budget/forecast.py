from model import *
from reduce import B
import csv
rows=np.loadtxt('fresh.in')
key=list(csv.DictReader(open('key.csv')))
dev=np.loadtxt('extra.in')
# Euclidean in log physical scales, linear lambda, G matched, reward/mode ignored.
def features(a):
 return np.c_[np.log(a[:,[4,5,8,9]]),a[:,7]]
devrates=np.genfromtxt('extra.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
devrates=devrates[devrates['endpoint']=='hit'].reshape(-1,len(B))
with open("forecast.csv","w") as out:
 w=csv.writer(out)
 w.writerow('id name N target timeF timeR localF localR innerF innerR nearest empF empR'.split())
 for j,(i,seed,n,G,r,b,A,l,C,e,F,M,mode) in enumerate(rows):
    assert i==j==int(key[j]['id']) and r!=.01
    name=key[j]['name']; target=int(key[j]['N'])
    N=np.unique(np.r_[B,target])
    t=[local(r,b,A,l,C,e,F,M,int(G),int(mode),a,N) for a in range(2)]
    inner_p=inner(r,b,A,l,C,e,N) if G==2 and mode==0 and l>1 else np.full((2,len(N)),np.nan)
    dist=np.linalg.norm(features(dev)-features(rows[j:j+1]),axis=1)
    near=np.argmin(np.where(dev[:,3]==G,dist,np.inf))
    for k,H in enumerate(N):
        base=devrates[near,np.argmin(abs(np.log(B/H)))]
        w.writerow([j,name,H,int(target==H),t[0][0],t[1][0],t[0][-1][k],t[1][-1][k],*inner_p[:,k],near,base['full']/256,base['reduced']/256])
