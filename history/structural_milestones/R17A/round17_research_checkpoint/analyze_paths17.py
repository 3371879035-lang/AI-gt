from env17 import *
from itertools import product
with threadpool_limits(1):
 zz=[(n,s,dict(np.load(ROOT17/f'results/paths_{n}_{s}.npz'))) for n in [3,5] for s in SEEDS]
 scores=[]
 for key in zz[0][2]:
  if key=='baseline':continue
  for target in [0,1]:
   for w in [-2,-1,-.5,-.25,.25,.5,1,1.5,2]:
    sc={3:[],5:[]};gain=[]
    for n,s,z in zz:
     p=z['baseline'].copy();p[:,target]*=np.exp(w*z[key][:,target]);q=pooled_score(p);sc[n].append(q);gain.append(q-pooled_score(z['baseline']))
    scores.append(dict(name=key,target=target,step=w,mean3=float(np.mean(sc[3])),mean5=float(np.mean(sc[5])),min_gain=min(gain),gains=gain))
 (ROOT17/'results/path_screening.json').write_text(json.dumps(scores,indent=2))
 for j in [0,1]:
  print('TARGET',j)
  for r in sorted([r for r in scores if r['target']==j],key=lambda a:-(a['mean3']+a['mean5']))[:15]:print(r)
