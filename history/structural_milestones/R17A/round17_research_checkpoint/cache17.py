from env17 import *
from joblib import Parallel,delayed
import argparse,warnings

def one(n,s,k):
 path=ROOT17/f'cache/{n}_{s}_{k}.joblib'
 if path.exists():return str(path)
 tr,va=fold_indices(n,s,len(Y))[k];t=time.time()
 with threadpool_limits(1),warnings.catch_warnings(record=True) as ww:
  off=inner_oof(X.iloc[tr],Y[tr]);m=Round16Regressor().fit(X.iloc[tr],Y[tr],CTX,off)
  pt=m.predict(X.iloc[tr]);pv=m.predict(X.iloc[va]);ref=R16/f'validation/fold_{n}_{s}_{k}.npz'
  error=float(abs(pv-np.load(ref)['candidate']).max()) if ref.exists() else None
  assert error is None or error<1e-7,error
  z=dict(model=m,tr=tr,va=va,inner=off,ptr=pt,pva=pv)
  joblib.dump(z,str(path)+'.tmp',compress=1);os.replace(str(path)+'.tmp',path)
  rec=dict(folds=n,seed=s,fold=k,seconds=time.time()-t,baseline=metrics(Y[va],pv),max_error_previous=error,inner_seed=20261031,warnings=[str(w.message) for w in ww])
  path.with_suffix('.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)
 return str(path)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=SEEDS);p.add_argument('--jobs',type=int,default=3);a=p.parse_args()
 Parallel(n_jobs=a.jobs)(delayed(one)(n,s,k) for s in a.seeds for n in [3,5] for k in range(n))
