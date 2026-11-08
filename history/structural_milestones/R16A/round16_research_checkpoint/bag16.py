"""Within-outer-training subsample ensemble; each inner fit remains within it."""
from setup16 import *
from run_round15 import inner_oof
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed
import argparse,warnings

def one(n,s,k,b,fraction=.9):
 dest=ROOT16/f'results/bag_{n}_{s}_{k}_{b}.npz'
 if dest.exists():return
 tr,va=fold_indices(n,s,len(Y))[k];rng=np.random.default_rng([160031,b,k,n]);tt=np.sort(rng.choice(tr,size=round(fraction*len(tr)),replace=False));t=time.time()
 with threadpool_limits(1),warnings.catch_warnings(record=True) as warns:
  off=inner_oof(X.iloc[tt],Y[tt]);model=Round15Regressor().fit(X.iloc[tt],Y[tt],CTX,off);p=model.predict(X.iloc[va])
 np.savez_compressed(dest,train_indices=tt,validation_indices=va,pred=p)
 dest.with_suffix('.json').write_text(json.dumps(dict(folds=n,seed=s,fold=k,bag=b,seconds=time.time()-t,training_rows=len(tt),inner_refits=3,metrics=metrics(Y[va],p),warnings=[str(v.message) for v in warns]),indent=2));print(n,s,k,b,time.time()-t,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folds',type=int,default=3);p.add_argument('--seed',type=int,default=20261031);p.add_argument('--bags',type=int,default=3);a=p.parse_args()
 Parallel(n_jobs=3)(delayed(one)(a.folds,a.seed,k,b) for k in range(a.folds) for b in range(a.bags))
 out=[]
 for b in range(a.bags):
  pred=np.zeros_like(Y)
  for k in range(a.folds):z=np.load(ROOT16/f'results/bag_{a.folds}_{a.seed}_{k}_{b}.npz');pred[z['validation_indices']]=z['pred']
  out.append(pred)
 pp=np.mean(out,axis=0);baseline=P15[f'{a.folds}fold_{a.seed}_candidate'];rows=[]
 for w in [-1,-.5,.25,.5,1.,1.5]:
  p=baseline+w*(pp-baseline);rows.append(dict(step=w,**metrics(Y,p)))
 np.savez_compressed(ROOT16/f'results/bag_{a.folds}_{a.seed}.npz',pred=pp,individual=np.array(out));(ROOT16/f'results/bag_{a.folds}_{a.seed}.json').write_text(json.dumps(rows,indent=2));print('AGGREGATE',rows,flush=True)
