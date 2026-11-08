from env18 import *
ALT=ROOT18/'evidence/alternate17'
rows=[]
for n in [3,5]:
 for s in SEEDS:
  z=np.load(ROOT18/f'results/short_curve_{n}_{s}.npz');b=z['baseline'];yy=z['actual'];old={k:np.zeros_like(Y) for k in ['anova','additive','old_pair','old_r8','lattice','candidate']}
  for k in range(n):
   d=np.load(ALT/f'validation/fold_{n}_{s}_{k}.npz');v=d['validation_indices'];assert np.array_equal(d['actual'],Y[v]);assert np.max(abs(d['baseline']-b[v]))<1e-9
   for name in old:old[name][v]=d[name]
  addon=old['anova']*np.array([.25,.5])+old['additive']*np.array([0,-1])+old['old_pair']*np.array([.25,0])+old['old_r8']*np.array([0,-.25])
  out=dict(actual=Y,baseline=b,addon=addon,alternate17=old['candidate'])
  for j in [0,1,3,4,5,6]:
   pp=b*np.exp(1.5*z['deltas'][j]+addon);out[f'transfer{j}']=pp
   rows.append(dict(folds=n,seed=s,index=j,score=metrics(Y,pp)['score'],baseline=metrics(Y,b)['score'],alternate17=metrics(Y,old['candidate'])['score']))
  np.savez_compressed(ROOT18/f'results/transfer_{n}_{s}.npz',**out)
(ROOT18/'results/transfer_scores.json').write_text(json.dumps(rows,indent=2))
for j in [0,1,3,4,5,6]:
 print(j,[(n,np.mean([a['score'] for a in rows if a['folds']==n and a['index']==j])) for n in [3,5]])
