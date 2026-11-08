"""Reproducible R17 train, inference and pooled-OOF validation.
--rebuild creates every outer model and all internal OOF models from scratch.
--reuse-baseline-cache is an explicit research accelerator, never called a refit.
"""
from env17 import *
from model17 import Round17Regressor
from joblib import Parallel,delayed
import argparse,warnings,zipfile

def frame(p):
 f=pd.DataFrame({'sample_id':TEST.sample_id.to_numpy(),'pred_tap_iron':p[:,0],'pred_tap_time_len':p[:,1]})
 assert len(f)==548 and f.sample_id.is_unique and np.isfinite(p).all() and (p>0).all()
 return f

def one(n,s,k,rebuild=False,reuse_baseline_cache=False):
 dest=ROOT17/f'validation/fold_{n}_{s}_{k}.npz'
 if dest.exists() and not rebuild:return json.loads(dest.with_suffix('.json').read_text())
 tr,va=fold_indices(n,s,len(Y))[k];t0=time.time();cache=ROOT17/f'cache/{n}_{s}_{k}.joblib'
 with threadpool_limits(1),warnings.catch_warnings(record=True) as warns:
  if reuse_baseline_cache and cache.exists():
   c=joblib.load(cache);assert np.array_equal(c['tr'],tr) and np.array_equal(c['va'],va)
   off=c['inner'];base=c['model'];base_refits=0;inner_refits=0
   meta=json.loads(cache.with_suffix('.json').read_text());assert meta['inner_seed']==20261031
  else:
   off=inner_oof(X.iloc[tr],Y[tr]);base=Round16Regressor().fit(X.iloc[tr],Y[tr],CTX,off);base_refits=1;inner_refits=3
  m=Round17Regressor().fit(X.iloc[tr],Y[tr],CTX,off,baseline=base);q=base.predict(X.iloc[va]);d=m.deltas(X.iloc[va],q);p=m.predict(X.iloc[va])
  np.savez_compressed(dest,train_indices=tr,validation_indices=va,actual=Y[va],baseline=q,candidate=p,**d)
 rec=dict(folds=n,seed=s,fold=k,seconds=time.time()-t0,baseline_refits=base_refits,inner_r8_refits=inner_refits,new_module_fits=3,inner_seed=20261031,baseline=metrics(Y[va],q),candidate=metrics(Y[va],p),freeze_sha256=sha(ROOT17/'frozen17.json'),warnings=[str(w.message) for w in warns])
 rec['gain']=rec['candidate']['score']-rec['baseline']['score']
 if s in SEEDS:
  z=dict(np.load(ROOT17/f'results/repeat_{n}_{s}.npz'));z.update(dict(np.load(ROOT17/f'results/repeat_additive_{n}_{s}.npz')));a=np.load(ROOT17/f'results/paths_{n}_{s}.npz')
  dd=np.c_[1.5*z['lattice31'][:,0]+.25*z['anova86'][:,0]+.25*a['delta12_pair'][:,0],.5*z['lattice31'][:,1]+.5*z['anova86'][:,1]-z['additive71'][:,1]-.25*a['r8'][:,1]]
  rec['max_difference_screened']=float(np.max(abs(p-(z['baseline']*np.exp(dd))[va])))
 dest.with_suffix('.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True);return rec

def validate(seeds,folds,jobs,rebuild=False,reuse_baseline_cache=False):
 records=Parallel(n_jobs=jobs)(delayed(one)(n,s,k,rebuild,reuse_baseline_cache) for n in folds for s in seeds for k in range(n))
 arr={'actual':Y,'sample_id':D.sample_id.to_numpy()};res=[]
 for n in folds:
  for s in seeds:
   p=np.zeros_like(Y);b=np.zeros_like(Y);cnt=np.zeros(len(Y),int)
   for k in range(n):
    z=np.load(ROOT17/f'validation/fold_{n}_{s}_{k}.npz');v=z['validation_indices'];p[v]=z['candidate'];b[v]=z['baseline'];cnt[v]+=1
   assert np.all(cnt==1)
   arr[f'{n}fold_{s}_candidate']=p;arr[f'{n}fold_{s}_baseline']=b
   res.append(dict(folds=n,seed=s,baseline=metrics(Y,b),candidate=metrics(Y,p),gain=metrics(Y,p)['score']-metrics(Y,b)['score']))
 stem=ROOT17/f'results/validation_{"_".join(map(str,seeds))}';np.savez_compressed(str(stem)+'.npz',**arr);Path(str(stem)+'.json').write_text(json.dumps(dict(partitions=res,folds=records),indent=2));print('COMPLETE',json.dumps(res),flush=True)

def train():
 t=time.time()
 with threadpool_limits(1),warnings.catch_warnings(record=True) as warns:
  off=inner_oof(X,Y);m=Round17Regressor().fit(X,Y,CTX,off);p=m.predict(XT);q=m.base.predict(XT);joblib.dump(m,ROOT17/'outputs/model17.joblib',compress=3)
 frame(p).to_csv(ROOT17/'outputs/result.csv',index=False,float_format='%.10f');frame(p).to_csv(ROOT17/'outputs/round17_research_predictions.csv',index=False,float_format='%.10f');frame(q).to_csv(ROOT17/'outputs/rebuilt_round16.csv',index=False,float_format='%.10f')
 with zipfile.ZipFile(ROOT17/'outputs/round17_bf_tap_predict_semifinal.zip','w',zipfile.ZIP_DEFLATED) as z:z.write(ROOT17/'outputs/result.csv','result.csv')
 prior=R16/'outputs/result.csv'
 rec=dict(seconds=time.time()-t,train_rows=len(Y),test_rows=len(p),inner_r8_refits=3,baseline_refits=1,new_module_fits=3,inner_seed=20261031,prediction_sha256=sha(ROOT17/'outputs/result.csv'),freeze_sha256=sha(ROOT17/'frozen17.json'),rebuilt_round16_sha256=sha(ROOT17/'outputs/rebuilt_round16.csv'),round16_reproduction_identical=prior.exists() and prior.read_bytes()==(ROOT17/'outputs/rebuilt_round16.csv').read_bytes(),mean_abs_change_vs_round16=abs(p-q).mean(0).tolist(),max_abs_change_vs_round16=abs(p-q).max(0).tolist(),lattice_diagnostics=m.lattice.diagnostics,warnings=[str(w.message) for w in warns],official_score=None)
 (ROOT17/'outputs/training_manifest.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)

def predict():
 with threadpool_limits(1):m=joblib.load(ROOT17/'outputs/model17.joblib');p=m.predict(XT)
 frame(p).to_csv(ROOT17/'outputs/reload.csv',index=False,float_format='%.10f');same=(ROOT17/'outputs/reload.csv').read_bytes()==(ROOT17/'outputs/result.csv').read_bytes()
 rec=dict(identical_bytes=same,sha256=sha(ROOT17/'outputs/reload.csv'));(ROOT17/'outputs/reload_manifest.json').write_text(json.dumps(rec,indent=2));assert same;print(json.dumps(rec))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('command',choices=['train','predict','validate']);a.add_argument('--seeds',nargs='+',type=int,default=SEEDS);a.add_argument('--folds',nargs='+',type=int,default=[3,5]);a.add_argument('--jobs',type=int,default=3);a.add_argument('--rebuild',action='store_true');a.add_argument('--reuse-baseline-cache',action='store_true');p=a.parse_args()
 if p.command=='train':train()
 elif p.command=='predict':predict()
 else:validate(p.seeds,p.folds,p.jobs,p.rebuild,p.reuse_baseline_cache)
