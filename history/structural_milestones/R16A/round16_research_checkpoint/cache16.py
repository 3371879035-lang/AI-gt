from setup16 import *
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed
import warnings,argparse

def one(n,s,k):
 path=ROOT16/f'cache/{n}_{s}_{k}.joblib'
 if path.exists():return str(path)
 tr,va=fold_indices(n,s,len(Y))[k];old=SOURCE/f'round9/results/validation/fold_{n}_{s}_{k}.npz';t=time.time()
 with threadpool_limits(1),warnings.catch_warnings(record=True) as w:
  if old.exists():
   z=np.load(old);assert np.array_equal(z['train_indices'],tr) and np.array_equal(z['inner_actual'],Y[tr]);off=z['inner_base'];inner=0
  else:
   from run_round15 import inner_oof
   off=inner_oof(X.iloc[tr],Y[tr]);inner=3
  m=Round15Regressor().fit(X.iloc[tr],Y[tr],CTX,off)
  pt=m.predict(X.iloc[tr]);pv=m.predict(X.iloc[va]);ref={target:getattr(m,target) for target in ['time','iron']}
  result=dict(tr=tr,va=va,ptr=pt,pva=pv,offset=off,model=m,**ref)
  joblib.dump(result,path,compress=3)
 err=float(np.max(abs(pv-P15[f'{n}fold_{s}_candidate'][va]))) if s in SEEDS else None
 if err is not None:assert err<1e-8,err
 print(json.dumps(dict(n=n,s=s,k=k,seconds=time.time()-t,reproduction_error=err,inner_refits=inner,warnings=[str(v.message) for v in w])),flush=True)
 return str(path)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=SEEDS);p.add_argument('--folds',nargs='+',type=int,default=[3,5]);p.add_argument('--jobs',type=int,default=3);a=p.parse_args()
 Parallel(n_jobs=a.jobs)(delayed(one)(n,s,k) for s in a.seeds for n in a.folds for k in range(n))
