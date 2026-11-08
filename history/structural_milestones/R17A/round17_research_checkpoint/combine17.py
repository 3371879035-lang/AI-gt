from env17 import *
from itertools import product
zz=[]
for n in [3,5]:
 for s in SEEDS:
  z=dict(np.load(ROOT17/f'results/repeat_{n}_{s}.npz'));z.update(dict(np.load(ROOT17/f'results/repeat_additive_{n}_{s}.npz')));a=dict(np.load(ROOT17/f'results/paths_{n}_{s}.npz'));z['path_pair']=a['delta12_pair'];z['path_r8']=a['r8'];zz.append((n,s,z))
rows=[]
for target in [0,1]:
 names=['lattice31','anova86','path_pair'] if target==0 else ['lattice31','anova86','additive71','path_r8']
 grids=([.25,.5,1,1.5,2],[0,.25,.5,1],[0,.25,.5]) if target==0 else ([0,.25,.5,.75,1],[0,.25,.5,1],[0,-.5,-1,-1.5],[0,-.25,-.5])
 for w in product(*grids):
  gs=[];scores={3:[],5:[]}
  for n,s,z in zz:
   delta=sum(wi*z[name][:,target] for wi,name in zip(w,names));p=z['baseline'].copy();p[:,target]*=np.exp(delta);score=pooled_score(p);scores[n].append(score);gs.append(score-pooled_score(z['baseline']))
  rows.append(dict(target=target,weights=dict(zip(names,w)),mean3=float(np.mean(scores[3])),mean5=float(np.mean(scores[5])),min_gain=min(gs),gains=gs,mean_gain=float(np.mean(gs))))
for target in [0,1]:
 print('TARGET',target)
 for row in sorted([r for r in rows if r['target']==target],key=lambda r:-r['mean_gain'])[:10]:print(row)
(ROOT17/'results/combination17.json').write_text(json.dumps(rows,indent=2))
