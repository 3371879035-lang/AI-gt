from setup16 import *
from tangent16 import TangentRefit
from itertools import product
from threadpoolctl import threadpool_limits
import argparse

def run(n,s):
 cases=[joblib.load(ROOT16/f'cache/{n}_{s}_{k}.joblib') for k in range(n)]
 configs=[dict(target=t,alpha=a,signal=g,weight=w,mode=m) for t,a,g,w,m in product(['time','iron'],[10,100,1000,10000],['mean','sign','huber'],[0,1],['all','coeff'])]
 rows=[];arrays={}
 for i,cfg in enumerate(configs):
  d=np.zeros_like(Y)
  for c in cases:
   tr,va=c['tr'],c['va'];m=TangentRefit(**cfg).fit(X.iloc[tr],Y[tr],c['ptr'],c[cfg['target']]);d[va]=m.predict(X.iloc[va])
  rr=[dict(step=w,**metrics(Y,P15[f'{n}fold_{s}_candidate']*np.exp(w*d))) for w in [-1,-.5,.25,.5,1]]
  row=dict(index=i,config=cfg,results=rr,best=max(rr,key=lambda r:r['score']));rows.append(row);arrays[f'c{i}']=d
  print(n,s,i,cfg,row['best']['step'],row['best']['score'],flush=True)
 np.savez_compressed(ROOT16/f'results/tangent_{n}_{s}.npz',**arrays)
 (ROOT16/f'results/tangent_{n}_{s}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folds',type=int,default=3);p.add_argument('--seed',type=int,default=20261031);a=p.parse_args()
 with threadpool_limits(1):run(a.folds,a.seed)
