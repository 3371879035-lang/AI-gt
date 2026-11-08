from setup16 import *
from lowrank16 import LowRankInteraction
from itertools import product
from threadpoolctl import threadpool_limits
import argparse

def run(n,s):
 cases=[joblib.load(ROOT16/f'cache/{n}_{s}_{k}.joblib') for k in range(n)];rows=[];arr={}
 configs=[dict(target=t,coordinate=c,penalty=p,signal=g) for t,c,p,g in product(['time','iron'],['response','core'],[.0001,.0003,.001,.003],['mean','sign'])]
 for i,cfg in enumerate(configs):
  d=np.zeros_like(Y);fits=[]
  for c in cases:
   tr,va=c['tr'],c['va'];m=LowRankInteraction(**cfg).fit(X.iloc[tr],Y[tr],c['ptr'],c['time'],c['iron']);d[va]=m.predict(X.iloc[va]);fits.append(m.diagnostics)
  rr=[dict(step=w,**metrics(Y,P15[f'{n}fold_{s}_candidate']*np.exp(w*d))) for w in [-.5,.25,.5,1.]];rows.append(dict(index=i,config=cfg,results=rr,best=max(rr,key=lambda r:r['score']),fits=fits));arr[f'c{i}']=d;print(n,s,i,cfg,rows[-1]['best']['step'],rows[-1]['best']['score'],flush=True)
 np.savez_compressed(ROOT16/f'results/lowrank_{n}_{s}.npz',**arr);(ROOT16/f'results/lowrank_{n}_{s}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folds',type=int,default=3);p.add_argument('--seed',type=int,default=20261031);a=p.parse_args()
 with threadpool_limits(1):run(a.folds,a.seed)
