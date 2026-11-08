from env18 import *
from joblib import Parallel,delayed
import warnings,argparse

def one(n,s,k):
 path=cachefile(n,s,k)
 if path.exists():return {'reuse':str(path)}
 tr,va=fold_indices(n,s,len(Y))[k];t=time.time()
 with threadpool_limits(1),warnings.catch_warnings(record=True) as w:
  off=inner_oof(X.iloc[tr],Y[tr]);m=Round16Regressor().fit(X.iloc[tr],Y[tr],CTX,off)
  ptr=m.predict(X.iloc[tr]);pva=m.predict(X.iloc[va]);r8=m.base.base.r12.base.base
  c=dict(tr=tr,va=va,actual=Y[tr],model=m,inner=off,inner_seed=20261031,ptr=ptr,pva=pva,ptr8=r8.predict(X.iloc[tr]),pva8=r8.predict(X.iloc[va]),time=m.base.time,iron=m.base.iron)
  joblib.dump(c,path,compress=1)
 rec=dict(n=n,seed=s,fold=k,seconds=time.time()-t,base16_refits=1,inner_refits=3,metrics=metrics(Y[va],pva),warnings=[str(v.message) for v in w])
 path.with_suffix('.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True);return rec
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seeds',nargs='+',type=int,default=[20261031]);a.add_argument('--folds',nargs='+',type=int,default=[3,5]);a.add_argument('--jobs',type=int,default=3);a=a.parse_args()
 Parallel(n_jobs=a.jobs)(delayed(one)(n,s,k) for s in a.seeds for n in a.folds for k in range(n))
