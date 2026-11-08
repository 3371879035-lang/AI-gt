"""Train/reload/replay validation of the frozen R16 model.
See README for development selection and unlabelled-feature context scope.
"""
from setup16 import *
from model16 import Round16Regressor
from run_round15 import inner_oof
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed
import argparse,hashlib,warnings,zipfile

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def one(n,s,k,rebuild=False):
 dest=ROOT16/f'validation/fold_{n}_{s}_{k}.npz'
 if dest.exists() and not rebuild:return json.loads(dest.with_suffix('.json').read_text())
 tr,va=fold_indices(n,s,len(Y))[k];t=time.time();cache=ROOT16/f'cache/{n}_{s}_{k}.joblib'
 with threadpool_limits(1),warnings.catch_warnings(record=True) as warns:
  off=inner_oof(X.iloc[tr],Y[tr]);base=Round15Regressor().fit(X.iloc[tr],Y[tr],CTX,off);base_refits=1;inner_refits=3
  model=Round16Regressor().fit(X.iloc[tr],Y[tr],CTX,off,baseline=base);p=model.predict(X.iloc[va]);q=model.base.predict(X.iloc[va]);delta=model.deltas(X.iloc[va])
  np.savez_compressed(dest,train_indices=tr,validation_indices=va,actual=Y[va],baseline=q,candidate=p,**delta)
 rec=dict(folds=n,seed=s,fold=k,seconds=time.time()-t,baseline_refits=base_refits,inner_r8_refits=inner_refits,correction_refits=4,baseline=metrics(Y[va],q),candidate=metrics(Y[va],p),gain=metrics(Y[va],p)['score']-metrics(Y[va],q)['score'],warnings=[str(w.message) for w in warns],freeze_sha256=sha(ROOT16/'frozen16.json'),inner_seed=20261031,inner_protocol='fresh_production_consistent')
 if s in SEEDS:
  r=dict(np.load(ROOT16/f'results/repeat_{n}_{s}.npz'));r.update(dict(np.load(ROOT16/f'results/extra_{n}_{s}.npz')));r.update(dict(np.load(ROOT16/f'results/joint_{n}_{s}.npz')))
  d=np.zeros_like(Y);d[:,0]=-.5*r['pair77'][:,0]-1.5*r['transport0'][:,0]-.75*r['lowrank26'][:,0];d[:,1]=-.25*r['joint0'][:,1];expected=P15[f'{n}fold_{s}_candidate']*np.exp(d)
  rec['difference_vs_historical_inner_seed94127_prediction']=float(abs(p-expected[va]).max())
 dest.with_suffix('.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True);return rec

def validate(seeds,folds,jobs,rebuild=False):
 records=Parallel(n_jobs=jobs)(delayed(one)(n,s,k,rebuild) for n in folds for s in seeds for k in range(n));arr={'actual':Y,'sample_id':D.sample_id.to_numpy()};results=[]
 for n in folds:
  for s in seeds:
   p=np.zeros_like(Y);b=np.zeros_like(Y);cnt=np.zeros(len(Y),int)
   for k in range(n):
    z=np.load(ROOT16/f'validation/fold_{n}_{s}_{k}.npz');v=z['validation_indices'];p[v]=z['candidate'];b[v]=z['baseline'];cnt[v]+=1
   assert np.all(cnt==1) and np.isfinite(p).all() and (p>0).all()
   arr[f'{n}fold_{s}_candidate']=p;arr[f'{n}fold_{s}_baseline']=b
   results.append(dict(folds=n,seed=s,baseline=metrics(Y,b),candidate=metrics(Y,p),gain=metrics(Y,p)['score']-metrics(Y,b)['score']))
 stem=ROOT16/f'results/validation_{"_".join(map(str,seeds))}';np.savez_compressed(str(stem)+'.npz',**arr);Path(str(stem)+'.json').write_text(json.dumps(dict(partitions=results,folds=records),indent=2));print('COMPLETE',json.dumps(results),flush=True)

def train():
 t=time.time()
 with threadpool_limits(1),warnings.catch_warnings(record=True) as warns:
  off=inner_oof(X,Y);m=Round16Regressor().fit(X,Y,CTX,off);p=m.predict(XT);q=m.base.predict(XT);joblib.dump(m,ROOT16/'outputs/model16.joblib',compress=3)
 f=pd.DataFrame({'sample_id':TEST.sample_id.to_numpy(),'pred_tap_iron':p[:,0],'pred_tap_time_len':p[:,1]});assert len(f)==548 and f.sample_id.is_unique and np.isfinite(p).all() and (p>0).all()
 f.to_csv(ROOT16/'outputs/round16_research_predictions.csv',index=False,float_format='%.10f');f.to_csv(ROOT16/'outputs/result.csv',index=False,float_format='%.10f')
 with zipfile.ZipFile(ROOT16/'outputs/round16_bf_tap_predict_semifinal.zip','w',zipfile.ZIP_DEFLATED) as z:z.write(ROOT16/'outputs/result.csv','result.csv')
 pd.DataFrame({'sample_id':TEST.sample_id.to_numpy(),'pred_tap_iron':q[:,0],'pred_tap_time_len':q[:,1]}).to_csv(ROOT16/'outputs/rebuilt_round15.csv',index=False,float_format='%.10f')
 rec=dict(seconds=time.time()-t,training_rows=len(Y),prediction_rows=len(p),inner_r8_refits=3,baseline_refits=1,correction_refits=4,prediction_sha256=sha(ROOT16/'outputs/result.csv'),freeze_sha256=sha(ROOT16/'frozen16.json'),mean_abs_change_vs_round15=abs(p-q).mean(0).tolist(),max_abs_change_vs_round15=abs(p-q).max(0).tolist(),warnings=[str(w.message) for w in warns],official_score=None)
 (ROOT16/'outputs/training_manifest.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)

def predict():
 with threadpool_limits(1):m=joblib.load(ROOT16/'outputs/model16.joblib');p=m.predict(XT)
 f=pd.DataFrame({'sample_id':TEST.sample_id.to_numpy(),'pred_tap_iron':p[:,0],'pred_tap_time_len':p[:,1]});f.to_csv(ROOT16/'outputs/reload.csv',index=False,float_format='%.10f');same=(ROOT16/'outputs/reload.csv').read_bytes()==(ROOT16/'outputs/result.csv').read_bytes()
 r=dict(identical_bytes=same,prediction_sha256=sha(ROOT16/'outputs/reload.csv'));(ROOT16/'outputs/reload_manifest.json').write_text(json.dumps(r,indent=2));assert same;print(r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['train','predict','validate']);p.add_argument('--seeds',nargs='+',type=int,default=SEEDS);p.add_argument('--folds',nargs='+',type=int,default=[3,5]);p.add_argument('--jobs',type=int,default=3);p.add_argument('--rebuild',action='store_true');a=p.parse_args()
 if a.command=='train':train()
 elif a.command=='predict':predict()
 else:validate(a.seeds,a.folds,a.jobs,a.rebuild)
