from env17 import *
from additive17 import *
from joblib import Parallel,delayed
import argparse,gc
CONFIGS=[dict(columns=c,basis=b,alpha=a,signal=g,source=s,orthogonal=o) for c,o in [('aux',True),('all',True),('all',False)] for b in ['poly','spline','rank'] for a in [100,1000,10000] for g in ['mean','sign'] for s in ['train','proxy']]

def run(n,s):
 arr={f'c{i}':np.zeros_like(Y) for i in range(len(CONFIGS))};base=np.zeros_like(Y)
 for k in range(n):
  cc=joblib.load(ROOT17/f'cache/{n}_{s}_{k}.joblib');tr,va=cc['tr'],cc['va'];m=cc['model'];base[va]=cc['pva'];t=time.time();p8=m.base.base.r12.base.base.predict(X.iloc[tr])
  for i,cfg in enumerate(CONFIGS):
   mod=AdditiveCorrection17(**cfg).fit(X.iloc[tr],Y[tr],cc['ptr'],m.base.time,m.base.iron,cc['inner'],p8);arr[f'c{i}'][va]=mod.predict(X.iloc[va])
  print('fold',n,s,k,time.time()-t,flush=True);del cc,m;gc.collect()
 records=[]
 for i,cfg in enumerate(CONFIGS):
  rr=[dict(step=w,**metrics(Y,base*np.exp(w*arr[f'c{i}']))) for w in [-1,-.5,.25,.5,1]];records.append(dict(index=i,config=cfg,results=rr,best=max(rr,key=lambda x:x['score'])))
 print('BEST',[(r['index'],r['config'],r['best']['step'],r['best']['score']) for r in sorted(records,key=lambda x:-x['best']['score'])[:8]],flush=True)
 np.savez_compressed(ROOT17/f'results/additive_{n}_{s}.npz',baseline=base,**arr);(ROOT17/f'results/additive_{n}_{s}.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folds',type=int,default=3);p.add_argument('--seed',type=int,default=20261031);a=p.parse_args()
 with threadpool_limits(1):run(a.folds,a.seed)
