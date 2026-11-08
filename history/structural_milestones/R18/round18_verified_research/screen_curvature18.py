from env18 import *
from curvature18 import CurvatureCorrection18
from joblib import Parallel,delayed
import argparse,itertools

def fold(n,s,k,configs):
 c=load_cache(n,s,k);tr=c['tr'];va=c['va'];out=[];tt=time.time()
 with threadpool_limits(1):
  for cf in configs:
   m=CurvatureCorrection18(**cf).fit(X.iloc[tr],Y[tr],c[cf['target']],c['ptr8']);out.append(m.predict(X.iloc[va]))
 print(n,s,k,'seconds',time.time()-tt,flush=True);return va,np.array(out)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seeds',nargs='+',type=int,default=SEEDS);a.add_argument('--folds',nargs='+',type=int,default=[3,5]);a=a.parse_args()
 cf=[dict(target=t,alpha=al,signal=s,degree=2) for t,al,s in itertools.product(['iron','time'],[10000.,100000.],['mean','sign'])];(ROOT18/'results/curvature_configs.json').write_text(json.dumps(cf,indent=2))
 for n in a.folds:
  for s in a.seeds:
   vals=Parallel(n_jobs=2)(delayed(fold)(n,s,k,cf) for k in range(n));ds=np.zeros((len(cf),len(Y),2))
   for v,dd in vals:ds[:,v]=dd
   z=np.load(ROOT18/f'results/transfer_{n}_{s}.npz');b=z['transfer1'];np.savez_compressed(ROOT18/f'results/curvature_{n}_{s}.npz',actual=Y,baseline=b,deltas=ds)
   rec=[]
   for j,c in enumerate(cf):
    for step in [-3.,-1.,1.]:
     pp=b*np.exp(step*ds[j]);sc=metrics(Y,pp)['score'];rec.append(dict(j=j,step=step,score=sc,gain=sc-metrics(Y,b)['score'],config=c))
   rec.sort(key=lambda a:-a['score']);(ROOT18/f'results/curvature_{n}_{s}.json').write_text(json.dumps(rec,indent=2));print(n,s,'TOP',json.dumps(rec[:8]),flush=True)
