"""Post-freeze prediction ablation; diagnostic only, never reselects a model."""
from setup16 import *
config=json.loads((ROOT16/'frozen16.json').read_text())
rows=[]
for n in [3,5]:
 for s in SEEDS+[914731]:
  p=np.zeros_like(Y);base=np.zeros_like(Y);ds={k:np.zeros_like(Y) for k in ['iron_surface','iron_transport','iron_lowrank','time_joint']}
  for k in range(n):
   z=np.load(ROOT16/f'validation/fold_{n}_{s}_{k}.npz');v=z['validation_indices'];p[v]=z['candidate'];base[v]=z['baseline']
   for key in ds:ds[key][v]=z[key]
  score=metrics(Y,p)['score'];entry={'folds':n,'seed':s,'baseline':metrics(Y,base),'final':metrics(Y,p),'removed_component_scores':{}}
  for key,d in ds.items():
   col=1 if key=='time_joint' else 0;q=p.copy();q[:,col]/=np.exp(config[key]['step']*d[:,col]);entry['removed_component_scores'][key]={'score':metrics(Y,q)['score'],'final_minus_removed':score-metrics(Y,q)['score']}
  rows.append(entry)
(ROOT16/'results/frozen_ablation.json').write_text(json.dumps({'scope':'Fixed-output leave-one-component-out, without refitting other components; uses evaluation labels for diagnosis after freeze; not independent evidence and not used to change the selected model.','partitions':rows},indent=2))
