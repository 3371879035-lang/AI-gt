"""Inner OOF construction of the entire R16 model, not only R8.
The learned calibrators will never see their outer validation labels.
"""
from env18 import *
from joblib import Parallel,delayed
from anchor18 import AnchoredCurve18
from compact18 import CompactCurve18
from jointcurve18 import JointShared18
import argparse,warnings
CORE_TIME=dict(target='time',center_mix=.5,group='both',grid=.005,temperature=2.,offset=0.,width='local',anchor_grid=.01)
CORE_IRON=dict(target='iron',center_mix=.5,group='pig_fuel2',grid=.01,temperature=2.,offset=0.,width='local')

def components(m,x):
 # Always the same finite collection, on the same input rows.
 p16=m.predict(x);p15=m.base.predict(x);p14=m.base.base.predict(x);p12=m.base.base.r12.predict(x);r8=m.base.base.r12.base.base;p8=r8.predict(x)
 rg=m.base.base.gen13.predict(x,m.base.base.latent13)
 return np.stack([p8,p12,rg,p14,p15,p16],axis=0)

def fit_core(m,x,y):
 p=m.predict(x)
 t=AnchoredCurve18(**CORE_TIME).fit(x,y,p,m.base.time,CTX)
 i=CompactCurve18(**CORE_IRON).fit(x,y,p,m.base.iron,CTX)
 return t,i

def predict_core(m,t,i,x):return m.predict(x)*np.exp(1.5*t.predict(x)+.5*i.predict(x))

def inner_one(n,s,k,j):
 root=ROOT18/'cache/inner16';root.mkdir(exist_ok=True);dest=root/f'{n}_{s}_{k}_{j}.npz'
 if dest.exists():return
 tr,va=fold_indices(n,s,len(Y))[k];a,b=fold_indices(3,20261031,len(tr))[j];it=tr[a];iv=tr[b];start=time.time()
 with threadpool_limits(1),warnings.catch_warnings(record=True) as w:
  off=inner_oof(X.iloc[it],Y[it]);m=Round16Regressor().fit(X.iloc[it],Y[it],CTX,off);p=components(m,X.iloc[iv]);t,i=fit_core(m,X.iloc[it],Y[it]);d=t.predict(X.iloc[iv]);e=i.predict(X.iloc[iv]);core=p[-1]*np.exp(1.5*d+.5*e)
  np.savez_compressed(dest,outer_train_indices=tr,inner_train_indices=it,inner_validation_indices=iv,inner_validation_relative=b,actual=Y[iv],components=p,core=core,time_delta=d,iron_delta=e)
 rec=dict(folds=n,seed=s,outer_fold=k,inner_fold=j,seconds=time.time()-start,r16_refits=1,r8_inner_refits=3,warnings=[str(x.message) for x in w]);dest.with_suffix('.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seeds',type=int,nargs='+',default=[20261031]);a.add_argument('--folds',type=int,nargs='+',default=[3]);a.add_argument('--jobs',type=int,default=3);a=a.parse_args()
 Parallel(n_jobs=a.jobs)(delayed(inner_one)(n,s,k,j) for n in a.folds for s in a.seeds for k in range(n) for j in range(3))
