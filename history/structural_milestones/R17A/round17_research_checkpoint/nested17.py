"""Nested train-only re-estimation of the actual branch graph.
Outer validation labels never enter coefficient fitting. The inner R16 fits
rebuild their own three-fold R8 calibration. This is deliberately expensive.
"""
from env17 import *
from path17 import paths
from lattice17 import LatticePosterior17
from joblib import Parallel,delayed
import argparse,warnings,gc

def expanded_paths(m,x,xfit,yfit,context):
 d=paths(m,x);p=m.predict(xfit)
 a=LatticePosterior17(target='time',shape='lattice',grid=.005,spread=0,offset=True).fit(xfit,yfit,p,m.base.time,context)
 d['lattice31']=a.predict(x);return d

def make_inner(n,s,k):
 dest=ROOT17/f'cache/nested_{n}_{s}_{k}.npz'
 if dest.exists():return
 tr,va=fold_indices(n,s,len(Y))[k];xx=X.iloc[tr];yy=Y[tr];arr={};p=np.zeros_like(yy);t=time.time();records=[]
 with threadpool_limits(1):
  for j,(a,b) in enumerate(fold_indices(3,170031,len(tr))):
   tic=time.time();off=inner_oof(xx.iloc[a],yy[a]);m=Round16Regressor().fit(xx.iloc[a],yy[a],CTX,off);p[b]=m.predict(xx.iloc[b]);dd=expanded_paths(m,xx.iloc[b],xx.iloc[a],yy[a],CTX)
   for key,v in dd.items():
    if key not in arr:arr[key]=np.zeros_like(yy)
    arr[key][b]=v
   records.append(dict(inner_fold=j,train_rows=len(a),validation_rows=len(b),seconds=time.time()-tic));del m,dd;gc.collect()
  np.savez_compressed(dest,outer_train=tr,actual=yy,baseline=p,**arr);dest.with_suffix('.json').write_text(json.dumps(dict(outer_folds=n,outer_seed=s,outer_fold=k,seconds=time.time()-t,inner_r16_fits=3,inner_r8_fits=9,records=records),indent=2));print('INNER_DONE',n,s,k,time.time()-t,flush=True)

def evaluate(n,s):
 configs=[dict(alpha=a,signal=g,intercept=c,step=w) for a in [.005,.025,.1,.5,2] for g in ['mean','sign'] for c in [0,.25] for w in [.5,1]]
 results={f'c{i}':np.zeros_like(Y) for i in range(len(configs))};base=np.zeros_like(Y);diagnostics=[]
 from anova17 import signal_transform
 for k in range(n):
  c=joblib.load(ROOT17/f'cache/{n}_{s}_{k}.joblib');tr,va=c['tr'],c['va'];q=dict(np.load(ROOT17/f'cache/nested_{n}_{s}_{k}.npz'));assert np.array_equal(q['outer_train'],tr)
  dd=expanded_paths(c['model'],X.iloc[va],X.iloc[tr],Y[tr],CTX);base[va]=c['pva'];names=list(dd);r=np.log(q['actual']/q['baseline'])
  for i,cfg in enumerate(configs):
   delta=np.zeros_like(c['pva'])
   for target in [0,1]:
    A=np.column_stack([q[key][:,target] for key in names]);B=np.column_stack([dd[key][:,target] for key in names]);mu=A.mean(0);A-=mu;B-=mu
    rr=r[:,target];ym=rr.mean();rr=rr-ym
    if cfg['signal']=='sign':rr=np.sign(rr)*rr.std()*np.sqrt(np.pi/2);rr-=rr.mean()
    coef=np.linalg.solve(A.T@A+cfg['alpha']*np.eye(len(names)),A.T@rr);delta[:,target]=B@coef+cfg['intercept']*ym
    if i in [0,20,40]:diagnostics.append(dict(fold=k,config_index=i,target=target,coef=dict(zip(names,coef.tolist()))))
   results[f'c{i}'][va]=cfg['step']*delta
  del c,q,dd;gc.collect()
 rec=[]
 for i,cfg in enumerate(configs):rec.append(dict(index=i,config=cfg,**metrics(Y,base*np.exp(results[f'c{i}']))))
 np.savez_compressed(ROOT17/f'results/nested_{n}_{s}.npz',baseline=base,**results);(ROOT17/f'results/nested_{n}_{s}.json').write_text(json.dumps(rec,indent=2));(ROOT17/f'results/nested_{n}_{s}_diagnostics.json').write_text(json.dumps(diagnostics,indent=2));print('BEST',sorted(rec,key=lambda r:-r['score'])[:6],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folds',type=int,default=3);p.add_argument('--seed',type=int,default=20261031);p.add_argument('--jobs',type=int,default=3);a=p.parse_args()
 Parallel(n_jobs=a.jobs)(delayed(make_inner)(a.folds,a.seed,k) for k in range(a.folds))
 with threadpool_limits(1):evaluate(a.folds,a.seed)
