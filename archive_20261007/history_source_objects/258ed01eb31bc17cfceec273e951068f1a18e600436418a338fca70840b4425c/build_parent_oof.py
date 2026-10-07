from __future__ import annotations
import os
# deterministic CPU before importing numerical libraries
os.environ['PYTHONHASHSEED']='0'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 os.environ[k]='1'
from pathlib import Path
import json, hashlib, shutil, sys, time, concurrent.futures, multiprocessing
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; RECIPE_DIR=ROOT/'recipe'; PROTO=ROOT/'fold_protocol'; OUT=ROOT/'oof'
SEEDS=[260927,260928,260931,260932,260933,260934]
FOLDS=['dev0','dev1','dev2']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_fold(f):
 q=json.loads((PROTO/f/'PROTOCOL.json').read_text(encoding='utf-8'))['fold']
 return np.asarray(q['train'],dtype=np.int64),np.asarray(q['valid'],dtype=np.int64)
def expert_job(args):
 fold,seed,tr,va,output = args
 # child process imports frozen copy only
 import importlib.util
 spec=importlib.util.spec_from_file_location('frozen_distribution',RECIPE_DIR/'distribution.py')
 D=importlib.util.module_from_spec(spec);spec.loader.exec_module(D)
 tr_df=pd.read_csv(DATA/'train_samples.csv').merge(pd.read_csv(DATA/'train_features.csv'),on='sample_id',how='left',sort=False,validate='one_to_one')
 all_features=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
 x=tr_df[all_features].to_numpy(float); y=tr_df[['tap_iron','tap_time_len']].to_numpy(float)
 recipe=json.loads((RECIPE_DIR/'recipe.json').read_text(encoding='utf-8'))
 pred,meta=D.fit_predict(recipe,x[tr],y[tr],x[va],seed=int(seed),feature_names=all_features)
 outp=Path(output);outp.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(outp,valid=va,pred=pred,selected_epochs=np.asarray(meta['selected_epochs'],dtype=np.int64),inner_indices_sha256=np.asarray(meta['inner_indices_sha256']))
 # only scalar-safe receipt; do not dump target arrays into JSON
 receipt={'fold':fold,'seed':int(seed),'train_rows':int(len(tr)),'valid_rows':int(len(va)),'prediction_sha256':sha(outp),'selected_epochs':int(meta['selected_epochs']),'inner_indices_sha256':meta['inner_indices_sha256'],'training_data_sha256':meta['training_data_sha256'],'evaluation_labels_used':bool(meta['evaluation_labels_used']),'evaluation_features_used_for_fitting':bool(meta['evaluation_features_used_for_fitting']),'runtime_seconds':float(meta['runtime_seconds'])}
 (outp.parent/'result.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 return receipt

def v20y_job(args):
 fold,tr,va,output=args
 # import frozen copied V20Y source chain from this snapshot
 sys.path.insert(0,str(ROOT/'v20y_source'))
 import v20y_model as M
 d=M.read_train(DATA)
 model=M.V20Y().fit(d.iloc[tr].reset_index(drop=True))
 pred=model.predict(d.iloc[va].drop(columns=M.TARGETS,errors='ignore').reset_index(drop=True))
 outp=Path(output);outp.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(outp,valid=va,pred=pred)
 receipt={'fold':fold,'train_rows':int(len(tr)),'valid_rows':int(len(va)),'prediction_sha256':sha(outp),'source_sha256':{n:sha(ROOT/'v20y_source'/n) for n in ['v20y_model.py','core.py','v16_pipeline.py','v17_pipeline.py','additive.py']}}
 (outp.parent/'result.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 return receipt

def main():
 if OUT.exists(): raise FileExistsError(OUT)
 OUT.mkdir()
 train_samples=pd.read_csv(DATA/'train_samples.csv'); train_features=pd.read_csv(DATA/'train_features.csv')
 if train_samples.sample_id.tolist()!=train_features.sample_id.tolist(): raise ValueError('row order differs')
 n=len(train_samples)
 folds={f:load_fold(f) for f in FOLDS}
 fold_ids=np.full(n,-1,dtype=np.int8)
 for j,f in enumerate(FOLDS):
  tr,va=folds[f]
  if len(set(tr.tolist())&set(va.tolist())): raise ValueError(f'overlap {f}')
  if np.any(fold_ids[va]>=0): raise ValueError('validation overlap')
  fold_ids[va]=j
 if (fold_ids<0).any() or len(np.unique(fold_ids))!=3: raise ValueError('incomplete folds')
 np.save(OUT/'fold_ids.npy',fold_ids)
 (OUT/'fold_protocol_summary.json').write_text(json.dumps({f:{'train_rows':int(len(tr)),'valid_rows':int(len(va)),'valid_sha256':hashlib.sha256(np.ascontiguousarray(va).tobytes()).hexdigest()} for f,(tr,va) in folds.items()},indent=2)+'\n')
 # train six T2 Time members per fold, fixed sources, independent files
 jobs=[]
 for f in FOLDS:
  tr,va=folds[f]
  for s in SEEDS: jobs.append((f,s,tr,va,OUT/'members'/f/f'expert_{s}.npz'))
 started=time.time(); receipts=[]
 # three workers: each run is single-threaded internally
 with concurrent.futures.ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as ex:
  for rec in ex.map(expert_job,jobs):
   receipts.append(rec); print('EXPERT_DONE',rec['fold'],rec['seed'],rec['runtime_seconds'],flush=True)
 # V20Y iron fold-local parent chain, sequentially deterministic
 iron_receipts=[]
 for f in FOLDS:
  tr,va=folds[f]
  rec=v20y_job((f,tr,va,OUT/'iron'/f'{f}.npz'));iron_receipts.append(rec);print('IRON_DONE',f,flush=True)
 # assemble complete OOF arrays
 mdv2=np.full((n,2),np.nan,float); parent=np.full((n,2),np.nan,float); iron=np.full(n,np.nan,float); members=np.full((n,len(SEEDS)),np.nan,float)
 for f in FOLDS:
  _,va=folds[f]
  z=np.load(ROOT/'fold_reference'/f/'champion_development_reference.npz',allow_pickle=False)
  idx=np.asarray(z['valid'],int); pred=np.asarray(z['pred'],float)
  if idx.shape!=va.shape or not np.array_equal(np.sort(idx),np.sort(va)): raise ValueError(f'MDV2 ref index mismatch {f}')
  mdv2[idx]=pred
  zi=np.load(OUT/'iron'/f'{f}.npz',allow_pickle=False); ii=np.asarray(zi['valid'],int);pp=np.asarray(zi['pred'],float)
  if not np.array_equal(ii,va): raise ValueError(f'iron index mismatch {f}')
  iron[ii]=pp[:,0]
  for j,s in enumerate(SEEDS):
   ze=np.load(OUT/'members'/f/f'expert_{s}.npz',allow_pickle=False); ie=np.asarray(ze['valid'],int); pe=np.asarray(ze['pred'],float)
   if not np.array_equal(ie,va): raise ValueError(f'expert index mismatch {f} {s}')
   members[ie,j]=pe[:,1]
 parent[:,0]=iron
 parent[:,1]=.5*mdv2[:,1]+.5*np.mean(members,axis=1)
 for name,a in [('mdv2_oof',mdv2),('member_time_oof',members),('iron_oof',iron),('parent_oof',parent)]:
  if not np.isfinite(a).all(): raise ValueError(f'nonfinite {name}')
  if (a<=0).any(): raise ValueError(f'nonpositive {name}')
  np.savez_compressed(OUT/(name+'.npz'),**({name:a}))
 meta={'snapshot_id':'parent_oof_t2_20260930_1','status':'READY','parent':'T2_6seed_ProductTime','rows':n,'folds':FOLDS,'member_seeds':SEEDS,'formula':'iron=fold-local V20Y parent Iron; time=0.5*MDV2 fold reference time + 0.5*mean(six fold-local T2 ProductAugmented expert Time predictions)','test_labels_used':False,'official_score_read':False,'shared_pool_read':False,'runtime_seconds':time.time()-started,'artifacts':{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in ['manifest.json']},'receipts':{'experts':receipts,'iron':iron_receipts}}
 (OUT/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
 print('READY',json.dumps({'rows':n,'seconds':meta['runtime_seconds'],'parent_sha':sha(OUT/'parent_oof.npz')},ensure_ascii=False),flush=True)
if __name__=='__main__':
 multiprocessing.freeze_support(); main()
