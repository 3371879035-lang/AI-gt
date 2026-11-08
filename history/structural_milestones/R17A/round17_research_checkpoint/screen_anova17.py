from env17 import *
from anova17 import *
import argparse,gc

def run(n,s):
 alphas=[10,100,1000];signals=['mean','root','sign'];configs=[];arr={}
 for coord in ['core','response']:
  for bw in [.7,1.5]:
   keys={}
   for order in [1,2,3]:
    for alpha in alphas:
     for sig in signals:
      idx=len(configs);cfg=dict(coordinate=coord,bandwidth=bw,order=order,alpha=alpha,signal=sig);configs.append(cfg);arr[f'c{idx}']=np.zeros_like(Y);keys[(order,alpha,sig)]=idx
   for k in range(n):
    t=time.time();case=joblib.load(ROOT17/f'cache/{n}_{s}_{k}.joblib');tr=case['tr'];va=case['va'];base=case['model'];p=case['ptr'];tm=base.base.time;im=base.base.iron
    model=AnovaKernel17(coordinate=coord,bandwidth=bw)
    K=model.setup(X.iloc[tr],tm,im);KV=model.kernels(model.coord.transform(X.iloc[va]));R=np.log(Y[tr]/p)
    RR=np.concatenate([signal_transform(R,sig) for sig in signals],1)
    for order in [1,2,3]:
     val,vec=eigh(K[order-1],overwrite_a=True,check_finite=False);val=np.maximum(val,0);V=vec.T@RR;P=KV[order-1]@vec/model.norms[order-1]
     for alpha in alphas:
      pp=P@(V/(val[:,None]+alpha))
      for j,sig in enumerate(signals):arr[f'c{keys[(order,alpha,sig)]}'][va]=pp[:,2*j:2*j+2]
     del vec,val,V,P
    print('fold',n,s,coord,bw,k,round(time.time()-t,2),flush=True);del K,KV,case,base;gc.collect()
 baseline=np.zeros_like(Y)
 for k in range(n):
  c=joblib.load(ROOT17/f'cache/{n}_{s}_{k}.joblib');baseline[c['va']]=c['pva']
 records=[]
 for i,cfg in enumerate(configs):
  rr=[dict(step=w,**metrics(Y,baseline*np.exp(w*arr[f'c{i}']))) for w in [-1,-.5,.25,.5,1]]
  records.append(dict(index=i,config=cfg,results=rr,best=max(rr,key=lambda r:r['score'])))
 print('BEST',sorted(records,key=lambda x:-x['best']['score'])[:8],flush=True)
 np.savez_compressed(ROOT17/f'results/anova_{n}_{s}.npz',baseline=baseline,**arr);(ROOT17/f'results/anova_{n}_{s}.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folds',type=int,default=3);p.add_argument('--seed',type=int,default=20261031);a=p.parse_args()
 with threadpool_limits(1):run(a.folds,a.seed)
