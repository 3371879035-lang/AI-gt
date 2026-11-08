from env17 import *
from tensor17 import *
import argparse,gc

def run(n,s):
 configs=[dict(mode=m,penalty=p,signal=g,coupled=c) for m in ['derivative_response','derivative_pair_response','pair_response','nonlinear_core'] for p in [.0001,.0003,.001,.003] for g in ['mean','root','sign'] for c in [False]]
 arr={f'c{i}':np.zeros_like(Y) for i in range(len(configs))};base=np.zeros_like(Y);diags=[]
 for k in range(n):
  case=joblib.load(ROOT17/f'cache/{n}_{s}_{k}.joblib');tr,va=case['tr'],case['va'];m=case['model'];base[va]=case['pva'];t=time.time()
  for i,cfg in enumerate(configs):
   mod=TensorInteraction17(**cfg).fit(X.iloc[tr],Y[tr],case['ptr'],m.base.time,m.base.iron);arr[f'c{i}'][va]=mod.predict(X.iloc[va]);diags.append(dict(fold=k,index=i,**mod.diagnostics))
  print('fold',n,s,k,time.time()-t,flush=True);del case,m;gc.collect()
 records=[]
 for i,cfg in enumerate(configs):
  rr=[dict(step=w,**metrics(Y,base*np.exp(w*arr[f'c{i}']))) for w in [-1,-.5,.25,.5,1]];records.append(dict(index=i,config=cfg,results=rr,best=max(rr,key=lambda x:x['score'])))
 print('BEST',sorted(records,key=lambda x:-x['best']['score'])[:8],flush=True)
 np.savez_compressed(ROOT17/f'results/tensor_{n}_{s}.npz',baseline=base,**arr);(ROOT17/f'results/tensor_{n}_{s}.json').write_text(json.dumps(records,indent=2));(ROOT17/f'results/tensor_{n}_{s}_diagnostics.json').write_text(json.dumps(diags,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folds',type=int,default=3);p.add_argument('--seed',type=int,default=20261031);a=p.parse_args()
 with threadpool_limits(1):run(a.folds,a.seed)
