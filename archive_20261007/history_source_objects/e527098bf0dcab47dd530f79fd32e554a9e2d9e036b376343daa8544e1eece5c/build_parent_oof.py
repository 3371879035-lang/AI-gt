from __future__ import annotations
import os
os.environ['PYTHONHASHSEED']='0'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import json, hashlib, sys, time, concurrent.futures, multiprocessing
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; RECIPE_DIR=ROOT/'recipe'; OUT=ROOT/os.environ.get('OOF_OUT','oof')
PARENT_SEEDS=[260927,260928,260931,260932,260933,260934]
ANCHOR_SEED=260926
ALL_SEEDS=[ANCHOR_SEED]+PARENT_SEEDS
FOLDS=['fold0','fold1','fold2']; FOLD_SEED=903
ALL_FEATURES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrsha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def make_protocol(n):
 out={};kf=KFold(n_splits=3,shuffle=True,random_state=FOLD_SEED)
 for j,(tr,va) in enumerate(kf.split(np.arange(n))): out[FOLDS[j]]={'train':tr.astype(int).tolist(),'valid':va.astype(int).tolist()}
 return out
def expert_job(args):
 fold,seed,tr,va,output=args
 import importlib.util
 spec=importlib.util.spec_from_file_location('frozen_distribution',RECIPE_DIR/'distribution.py'); D=importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
 samples=pd.read_csv(DATA/'train_samples.csv'); feats=pd.read_csv(DATA/'train_features.csv'); df=samples.merge(feats,on='sample_id',how='left',sort=False,validate='one_to_one')
 x=df[ALL_FEATURES].to_numpy(float); y=df[['tap_iron','tap_time_len']].to_numpy(float); recipe=json.loads((RECIPE_DIR/'recipe.json').read_text(encoding='utf-8'))
 pred,meta=D.fit_predict(recipe,x[tr],y[tr],x[va],seed=int(seed),feature_names=ALL_FEATURES)
 outp=Path(output);outp.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(outp,valid=va,pred=pred,selected_epochs=np.asarray(meta['selected_epochs'],dtype=np.int64),inner_indices_sha256=np.asarray(meta['inner_indices_sha256']))
 rec={'fold':fold,'seed':int(seed),'train_rows':int(len(tr)),'valid_rows':int(len(va)),'prediction_sha256':sha(outp),'selected_epochs':int(meta['selected_epochs']),'inner_indices_sha256':meta['inner_indices_sha256'],'training_data_sha256':meta['training_data_sha256'],'evaluation_labels_used':bool(meta['evaluation_labels_used']),'evaluation_features_used_for_fitting':bool(meta['evaluation_features_used_for_fitting']),'runtime_seconds':float(meta['runtime_seconds'])}
 (outp.parent/'result.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); return rec
def v20y_job(args):
 fold,tr,va,output=args; sys.path.insert(0,str(ROOT/'v20y_source')); import v20y_model as M
 d=M.read_train(DATA); model=M.V20Y().fit(d.iloc[tr].reset_index(drop=True)); pred=model.predict(d.iloc[va].drop(columns=M.TARGETS,errors='ignore').reset_index(drop=True))
 outp=Path(output);outp.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(outp,valid=va,pred=pred)
 rec={'fold':fold,'train_rows':int(len(tr)),'valid_rows':int(len(va)),'prediction_sha256':sha(outp),'source_sha256':{n:sha(ROOT/'v20y_source'/n) for n in ['v20y_model.py','core.py','v16_pipeline.py','v17_pipeline.py','additive.py']}}
 (outp.parent/'result.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); return rec
def main():
 if OUT.exists(): raise FileExistsError(OUT)
 OUT.mkdir(parents=True); df=pd.read_csv(DATA/'train_samples.csv').merge(pd.read_csv(DATA/'train_features.csv'),on='sample_id',how='left',sort=False,validate='one_to_one'); n=len(df)
 protocol=make_protocol(n); (OUT/'protocol_3fold.json').write_text(json.dumps({'n':n,'n_splits':3,'shuffle':True,'random_state':FOLD_SEED,'folds':protocol},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 fold_ids=np.full(n,-1,dtype=np.int8); folds={}
 for j,f in enumerate(FOLDS):
  tr=np.asarray(protocol[f]['train'],dtype=np.int64); va=np.asarray(protocol[f]['valid'],dtype=np.int64); folds[f]=(tr,va)
  if np.any(fold_ids[va]>=0):
   raise ValueError('validation overlap')
  fold_ids[va]=j
  if len(set(tr.tolist())&set(va.tolist())):
   raise ValueError('train/valid overlap')
 if (fold_ids<0).any() or sorted(np.bincount(fold_ids,minlength=3).tolist()) != [918,918,918]: raise ValueError('incomplete 3fold')
 np.save(OUT/'fold_ids.npy',fold_ids)
 started=time.time(); jobs=[]
 for f in FOLDS:
  tr,va=folds[f]
  for s in ALL_SEEDS: jobs.append((f,s,tr,va,OUT/'members'/f/f'expert_{s}.npz'))
 receipts=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as ex:
  for rec in ex.map(expert_job,jobs): receipts.append(rec); print('EXPERT_DONE',rec['fold'],rec['seed'],flush=True)
 iron_receipts=[]
 for f in FOLDS:
  tr,va=folds[f]; rec=v20y_job((f,tr,va,OUT/'iron'/f'{f}.npz')); iron_receipts.append(rec); print('IRON_DONE',f,flush=True)
 member=np.full((n,len(PARENT_SEEDS)),np.nan); anchor=np.full(n,np.nan); mdv2=np.full(n,np.nan); parent_time=np.full(n,np.nan); iron=np.full(n,np.nan)
 for f in FOLDS:
  tr,va=folds[f]; zvals={}
  for s in ALL_SEEDS:
   z=np.load(OUT/'members'/f/f'expert_{s}.npz',allow_pickle=False); idx=np.asarray(z['valid'],int); pred=np.asarray(z['pred'],float)
   if not np.array_equal(idx,va): raise ValueError('member index mismatch')
   zvals[s]=pred[:,1]
  anchor[va]=zvals[ANCHOR_SEED];
  for j,s in enumerate(PARENT_SEEDS): member[va,j]=zvals[s]
  mdv2[va]=2*zvals[ANCHOR_SEED]-0.5*(zvals[260927]+zvals[260928])
  zi=np.load(OUT/'iron'/f'{f}.npz',allow_pickle=False); ii=np.asarray(zi['valid'],int); pp=np.asarray(zi['pred'],float)
  if not np.array_equal(ii,va): raise ValueError('iron index mismatch')
  iron[ii]=pp[:,0]
 parent_time=.5*mdv2+.5*np.mean(member,axis=1)
 parent=np.c_[iron,parent_time]
 for name,a in [('anchor_time_oof',anchor),('mdv2_time_oof',mdv2),('member_time_oof',member),('iron_oof',iron),('parent_oof',parent)]:
  if not np.isfinite(a).all() or (a<=0).any(): raise ValueError(f'invalid {name}')
  np.savez_compressed(OUT/(name+'.npz'),**{name:a})
 manifest={'snapshot_id':'parent_oof_t2_20260930_2','status':'READY_RECONSTRUCTED_3FOLD','parent':'T2_6seed_ProductTime','rows':n,'folds':FOLDS,'fold_protocol':'KFold(n_splits=3,shuffle=True,random_state=903), source-frozen in protocol_3fold.json','member_seeds':PARENT_SEEDS,'anchor_seed':ANCHOR_SEED,'formula':'fold-local anchor=ProductAugmented seed260926; MDV2_time=2*anchor_time-mean(seed260927,seed260928); parent_time=0.5*MDV2_time+0.5*mean(six parent expert times); parent_iron=fold-local V20Y Iron','test_labels_used':False,'official_score_read':False,'shared_pool_read':False,'stochastic_controls':{'PYTHONHASHSEED':'0','torch_num_threads':1,'threadpool_limits':1,'catboost_thread_count':1},'runtime_seconds':time.time()-started,'artifacts':{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest.json'},'receipts':{'experts':receipts,'iron':iron_receipts}}
 (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8'); print('READY',json.dumps({'rows':n,'seconds':manifest['runtime_seconds'],'parent_sha':sha(OUT/'parent_oof.npz')},ensure_ascii=False),flush=True)
if __name__=='__main__': multiprocessing.freeze_support(); main()
