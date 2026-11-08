from setup16 import *
from transport16 import ResponseTransport
from itertools import product
from threadpoolctl import threadpool_limits
import argparse

def run(n,s):
 cases=[joblib.load(ROOT16/f'cache/{n}_{s}_{k}.joblib') for k in range(n)];rows=[];arr={}
 configs=[dict(target=t,mode=m,alpha=a,signal=g,order=o) for t,m,a,g,o in product(['time','iron'],['response','gated'],[100,1000,10000],['mean','sign'],[1,2])]
 for i,cfg in enumerate(configs):
  d=np.zeros_like(Y)
  for c in cases:
   tr,va=c['tr'],c['va'];m=ResponseTransport(**cfg).fit(X.iloc[tr],Y[tr],c['ptr'],c['time'],c['iron']);d[va]=m.predict(X.iloc[va])
  rr=[dict(step=w,**metrics(Y,P15[f'{n}fold_{s}_candidate']*np.exp(w*d))) for w in [-.5,.25,.5,1.]];rows.append(dict(index=i,config=cfg,results=rr,best=max(rr,key=lambda r:r['score'])));arr[f'c{i}']=d;print(n,s,i,cfg,rows[-1]['best']['step'],rows[-1]['best']['score'],flush=True)
 np.savez_compressed(ROOT16/f'results/transport_{n}_{s}.npz',**arr);(ROOT16/f'results/transport_{n}_{s}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folds',type=int,default=3);p.add_argument('--seed',type=int,default=20261031);a=p.parse_args()
 with threadpool_limits(1):run(a.folds,a.seed)
