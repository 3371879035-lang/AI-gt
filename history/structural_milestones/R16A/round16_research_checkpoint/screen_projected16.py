from setup16 import *
from projected16 import ProjectedCore
from itertools import product
from threadpoolctl import threadpool_limits
import argparse

def run(n,s):
 cases=[joblib.load(ROOT16/f'cache/{n}_{s}_{k}.joblib') for k in range(n)]
 configs=[dict(target=t,mode=m,rotation_reg=reg,anchor=a,signal='linear') for t,m in [('time','pair'),('time','main'),('iron','main')] for reg,a in product([3,10,30],[3,15])]
 configs += [dict(target=t,mode='none',rotation_reg=10,anchor=a,signal='soft_l1') for t,a in product(['time','iron'],[3,15])]
 rows=[];arrays={}
 for i,cfg in enumerate(configs):
  d=np.zeros_like(Y);fits=[]
  for c in cases:
   tr,va=c['tr'],c['va'];m=ProjectedCore(**cfg).fit(X.iloc[tr],Y[tr],c['ptr'],c[cfg['target']]);d[va]=m.predict(X.iloc[va]);fits.append(m.diagnostics)
  rr=[dict(step=w,**metrics(Y,P15[f'{n}fold_{s}_candidate']*np.exp(w*d))) for w in [-.5,.25,.5,1.]]
  row=dict(index=i,config=cfg,results=rr,best=max(rr,key=lambda r:r['score']),fits=fits);rows.append(row);arrays[f'c{i}']=d
  print(n,s,i,cfg,row['best']['step'],row['best']['score'],flush=True)
 np.savez_compressed(ROOT16/f'results/projected_{n}_{s}.npz',**arrays);(ROOT16/f'results/projected_{n}_{s}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folds',type=int,default=3);p.add_argument('--seed',type=int,default=20261031);a=p.parse_args()
 with threadpool_limits(1):run(a.folds,a.seed)
