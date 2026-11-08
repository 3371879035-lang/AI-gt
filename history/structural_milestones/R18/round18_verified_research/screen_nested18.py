from env18 import *
from nested18 import components,fit_core
from calibrator18 import NestedCombination18
from joblib import Parallel,delayed
import argparse,itertools

def gather(n,s,k):
 c=load_cache(n,s,k);tr=c['tr'];cv=np.zeros((6,len(tr),2));core=np.zeros((len(tr),2));di=np.zeros_like(core);dt=np.zeros_like(core);count=np.zeros(len(tr))
 for j in range(3):
  z=np.load(ROOT18/f'cache/inner16/{n}_{s}_{k}_{j}.npz');idx=z['inner_validation_relative'];assert np.array_equal(z['outer_train_indices'],tr) and np.array_equal(z['actual'],Y[tr[idx]])
  cv[:,idx]=z['components'];di[idx]=z['iron_delta'];dt[idx]=z['time_delta'];count[idx]+=1
 assert np.all(count==1)
 # Screening uses time-only core; no failed iron transfer is forced into the mean.
 core=cv[-1]*np.exp(1.5*dt)
 return c,cv,core,di

def fold(n,s,k,configs):
 c,cp,core,di=gather(n,s,k);tr=c['tr'];va=c['va'];m=c['model'];t,i=fit_core(m,X.iloc[tr],Y[tr]);v=X.iloc[va];vp=components(m,v);td=t.predict(v);iv=i.predict(v);vc=vp[-1]*np.exp(1.5*td);out=[];diag=[]
 for cf in configs:
  cal=NestedCombination18(**cf).fit(Y[tr],cp,core,di);out.append(cal.predict(vp,vc,iv));diag.append(cal.diagnostics)
 return va,c['pva'],vc,np.array(out),diag

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seeds',nargs='+',type=int,default=[20261031]);a.add_argument('--folds',nargs='+',type=int,default=[3,5]);a=a.parse_args()
 configs=[dict(tau=tau,intercept_sd=sd,signal=signal) for tau,sd,signal in itertools.product([.25,.5,1.,'evidence'],[0.,.001],['mean','sign'])]
 (ROOT18/'results/nested_configs.json').write_text(json.dumps(configs,indent=2))
 for n in a.folds:
  for s in a.seeds:
   with threadpool_limits(1):rr=Parallel(n_jobs=2)(delayed(fold)(n,s,k,configs) for k in range(n))
   b=np.zeros_like(Y);core=np.zeros_like(Y);p=np.zeros((len(configs),len(Y),2));diagnostics=[]
   for v,bb,cc,pp,dd in rr:b[v]=bb;core[v]=cc;p[:,v]=pp;diagnostics.append(dd)
   np.savez_compressed(ROOT18/f'results/nested_{n}_{s}.npz',actual=Y,baseline=b,core=core,predictions=p)
   rec=[dict(config=cf,j=j,score=metrics(Y,p[j])['score'],gain_vs_core=metrics(Y,p[j])['score']-metrics(Y,core)['score'],gain_vs_base=metrics(Y,p[j])['score']-metrics(Y,b)['score']) for j,cf in enumerate(configs)]
   rec.sort(key=lambda a:-a['score']);(ROOT18/f'results/nested_{n}_{s}.json').write_text(json.dumps(dict(configs=rec,diagnostics=diagnostics),indent=2));print(n,s,'BASE',metrics(Y,b),'CORE',metrics(Y,core),'TOP',json.dumps(rec[:10]),flush=True)
