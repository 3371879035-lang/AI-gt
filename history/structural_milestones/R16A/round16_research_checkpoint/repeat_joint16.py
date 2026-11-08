from setup16 import *
from joint16 import JointResponseCorrection
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed
from itertools import product

def one(n,s):
 cases=[joblib.load(ROOT16/f'cache/{n}_{s}_{k}.joblib') for k in range(n)];rows=[];arr={}
 for idx,(a,b) in enumerate(product([100,1000],[100,1000])):
  d=np.zeros_like(Y);cfg=dict(pair_alpha=a,transport_alpha=b)
  for c in cases:
   tr,va=c['tr'],c['va'];m=JointResponseCorrection(**cfg).fit(X.iloc[tr],Y[tr],c['ptr'],c['time'],c['iron']);d[va]=m.predict(X.iloc[va])
  arr[f'joint{idx}']=d;rows.append(dict(index=idx,config=cfg,results=[dict(step=w,**metrics(Y,P15[f'{n}fold_{s}_candidate']*np.exp(w*d))) for w in [-.25,-.5,-.75,.25,.5]]))
 np.savez_compressed(ROOT16/f'results/joint_{n}_{s}.npz',**arr);(ROOT16/f'results/joint_{n}_{s}.json').write_text(json.dumps(rows,indent=2));print(n,s,[(r['index'],max(r['results'],key=lambda a:a['score'])['score']) for r in rows],flush=True)
if __name__=='__main__':
 with threadpool_limits(1):Parallel(n_jobs=3)(delayed(one)(n,s) for n in [3,5] for s in SEEDS)
