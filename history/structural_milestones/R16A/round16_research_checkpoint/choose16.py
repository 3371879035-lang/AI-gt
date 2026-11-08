from setup16 import *
from itertools import product
parts=[(n,s) for n in [3,5] for s in SEEDS]
D=[]
for n,s in parts:
 d=dict(np.load(ROOT16/f'results/repeat_{n}_{s}.npz'));d.update(dict(np.load(ROOT16/f'results/extra_{n}_{s}.npz')));D.append(d)
base=np.stack([P15[f'{n}fold_{s}_candidate'] for n,s in parts]);mu=Y.sum(0)
def evaluate(pred):
 wmape=abs(pred-Y[None,:,:]).sum(1)/mu[None,:];return 100.-50*wmape.sum(1)
base_scores=evaluate(base);print('BASE',base_scores,base_scores[:3].mean(),base_scores[3:].mean())
for k in D[0]:
 x=np.stack([d[k] for d in D]);sc=evaluate(base*np.exp(-.25*x));g=sc-base_scores
 print(k,'-.25',np.round(g,6),'mean',g[:3].mean(),g[3:].mean())
# Avoid combining variants of the same family. Fixed shortlist before combination.
keys=['pair24','pair77','transport0','lowrank26'];dirs=np.stack([np.stack([d[k] for d in D]) for k in keys])
rows=[]
for w in product([0.,-.25,-.5],repeat=4):
 if sum(v!=0 for v in w)>3:continue
 sc=evaluate(base*np.exp(np.einsum('k,kpnt->pnt',np.array(w),dirs)));gain=sc-base_scores;m3=sc[:3].mean();m5=sc[3:].mean()
 rows.append(dict(weights=list(w),scores=sc.tolist(),mean3=float(m3),mean5=float(m5),objective=float((m3+m5)/2),min_gain=float(gain.min()),positive_partitions=int(sum(gain>0))))
rows.sort(key=lambda r:-r['objective']);(ROOT16/'results/combination_selection.json').write_text(json.dumps(dict(keys=keys,base_scores=base_scores.tolist(),candidates=rows),indent=2));print('BEST');print(*rows[:10],sep='\n')
