from setup16 import *
from tangent16 import TangentRefit
from pair16 import PairDerivativeCorrection
from projected16 import ProjectedCore
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed

def one(n,s):
 cases=[joblib.load(ROOT16/f'cache/{n}_{s}_{k}.joblib') for k in range(n)];rows=[];arr={}
 entries=[]
 for family,indices in [('pair',[24,32,77,38]),('tangent',[68,80]),('projected',[16])]:
  source=json.loads((ROOT16/f'results/{family}_3_20261031.json').read_text())
  for idx in indices:entries.append(dict(family=family,index=idx,config=source[idx]['config']))
 for ent in entries:
  d=np.zeros_like(Y);cfg=ent['config'];family=ent['family']
  for c in cases:
   tr,va=c['tr'],c['va'];pred=c['ptr']
   if cfg.get('offset')=='r8':pred=c['model'].base.r12.base.base.predict(X.iloc[tr])
   cls={'pair':PairDerivativeCorrection,'tangent':TangentRefit,'projected':ProjectedCore}[family]
   ref=c['time' if family=='pair' else cfg['target']]
   mod=cls(**cfg).fit(X.iloc[tr],Y[tr],pred,ref);d[va]=mod.predict(X.iloc[va])
  ent['results']=[dict(step=w,**metrics(Y,P15[f'{n}fold_{s}_candidate']*np.exp(w*d))) for w in [-1.,-.75,-.5,-.25,.25,.5,1.]]
  arr[f'{family}{ent["index"]}']=d;rows.append(ent)
 np.savez_compressed(ROOT16/f'results/repeat_{n}_{s}.npz',**arr);(ROOT16/f'results/repeat_{n}_{s}.json').write_text(json.dumps(rows,indent=2));print(n,s,[(r['family'],r['index'],max(r['results'],key=lambda a:a['score'])['score']) for r in rows],flush=True)
if __name__=='__main__':
 with threadpool_limits(1):Parallel(n_jobs=3)(delayed(one)(n,s) for n in [3,5] for s in SEEDS)
