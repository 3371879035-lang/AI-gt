from setup16 import *
from itertools import product
parts=[(n,s) for n in [3,5] for s in SEEDS];D=[]
for n,s in parts:
 d=dict(np.load(ROOT16/f'results/repeat_{n}_{s}.npz'));d.update(dict(np.load(ROOT16/f'results/extra_{n}_{s}.npz')))
 if (ROOT16/f'results/joint_{n}_{s}.npz').exists():d.update(dict(np.load(ROOT16/f'results/joint_{n}_{s}.npz')))
 D.append(d)
base=np.stack([P15[f'{n}fold_{s}_candidate'] for n,s in parts]);base_loss=abs(base-Y[None,:,:]).sum(1)/Y.sum(0)[None,:]
configs={0:['pair77','transport0','lowrank26'],1:['pair24','transport0']};out={}
for j,keys in configs.items():
 dirs=np.stack([np.stack([d[k][:,j] for d in D]) for k in keys]);rows=[]
 for w in product([-1.,-.75,-.5,-.25,0.],repeat=len(keys)):
  p=base[:,:,j]*np.exp(np.einsum('k,kpn->pn',np.array(w),dirs));l=abs(p-Y[:,j][None,:]).sum(1)/Y[:,j].sum();g=50*(base_loss[:,j]-l)
  rows.append(dict(weights=list(w),loss=l.tolist(),gains=g.tolist(),gain3=float(g[:3].mean()),gain5=float(g[3:].mean()),objective=float(g.mean())))
 rows.sort(key=lambda r:-r['objective']);out[str(j)]=dict(keys=keys,ranked=rows);print(j,keys,*rows[:3],sep='\n')
(ROOT16/'results/targetwise_selection.json').write_text(json.dumps(out,indent=2))
best=[out[str(j)]['ranked'][0] for j in range(2)]
sc=100-50*(np.array(best[0]['loss'])+np.array(best[1]['loss']));print('COMBINED',sc,sc[:3].mean(),sc[3:].mean())
