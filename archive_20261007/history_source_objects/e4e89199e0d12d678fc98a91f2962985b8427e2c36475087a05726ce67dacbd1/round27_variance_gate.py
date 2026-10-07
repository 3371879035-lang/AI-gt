from __future__ import annotations
"""Round27: fold-local variance-aware bounded expert aggregation.

R25 is the parent candidate. Nine experts are refit inside each outer training
fold to obtain gate-fitting predictions; cached held-out predictions are used
for exact scoring. No test labels/official score/RL/upload.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util, json, hashlib, math, time
import numpy as np
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits
ROOT=Path(r"D:\\AI+钢铁"); R=ROOT/r"research/overnight_20260929"; CACHE=R/'pool'; OUT=R/'round27_variance_gate.json'; LOG=R/'round27_stdout.log'; CURVES=R/'round27_curves.json'
SRC=ROOT/r"work/repro/overnight.py"; head=SRC.read_text(encoding='utf-8').split('T0 = time.time()')[0]
ns={'__name__':'round27_variance_gate'}; exec(compile(head,str(SRC),'exec'),ns)
D_BASE=ns['D']
def load_mod(name,p):
 sp=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
D_RG=load_mod('distribution_residual_gate_r27',R/'distribution_residual_gate.py'); D_RAT=load_mod('distribution_min_epoch_r27',R/'distribution_min_epoch.py')
FOLDS=('dev0','dev1','dev2'); BASE=(260927,260928,260931,260932,260933,260934); RG=(260957,260958); RAT=260960
SEED_BY={'base_260927':260927,'base_260928':260928,'base_260931':260931,'base_260932':260932,'base_260933':260933,'base_260934':260934,'rg12_260957':260957,'rg12_260958':260958,'ratio32_260960':RAT}
LABELS=list(SEED_BY)
BASE_RECIPE=json.loads((ROOT/r'repro_repo/work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']; P0=json.loads(json.dumps(BASE_RECIPE['pair_names']))
def cfg_base(): return json.loads(json.dumps(BASE_RECIPE))
def cfg_rg():
 r=cfg_base(); r.update(target_scope='time',mode='median_mae',width=12,depth=2,backbone='additive',pair_names=P0,interaction_kind='residual_gate',min_epochs=max(80,int(r.get('min_epochs',80))),epochs=max(240,int(r.get('epochs',240)))); return r
def cfg_rat():
 r=cfg_base(); r.update(target_scope='time',mode='median_mae',width=32,depth=2,backbone='additive',pair_names=P0,interaction_kind='product_augmented',min_epochs=max(80,int(r.get('min_epochs',80))),epochs=max(240,int(r.get('epochs',240)))); return r
# Helpers

def say(msg):
 print(msg,flush=True)
 with LOG.open('a',encoding='utf-8') as f:f.write(str(msg)+'\n')

def clean(v):
 if isinstance(v,np.ndarray): return None
 if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items() if not isinstance(x,np.ndarray)}
 if isinstance(v,(list,tuple)): return [clean(x) for x in v]
 if isinstance(v,(np.integer,)): return int(v)
 if isinstance(v,(np.floating,)): return float(v)
 if isinstance(v,(np.bool_,)): return bool(v)
 return v

def fit_component(label,fold):
 tr,va=ns['FOLDS'][fold]; seed=SEED_BY[label]; Xtr=ns['X'][tr]; Ytr=ns['Y'][tr]
 t=time.time()
 try:
  if label.startswith('base_'):
   with threadpool_limits(limits=1): pred,meta=D_BASE.fit_predict(cfg_base(),Xtr,Ytr,Xtr,seed=seed,feature_names=ns['NAMES'])
   arr=np.asarray(meta['train_predictions'][:,1],float); tag='base'
  elif label.startswith('rg12_'):
   with threadpool_limits(limits=1): pred,meta=D_RG.fit_predict(cfg_rg(),Xtr,Ytr,Xtr,seed=seed,feature_names=ns['NAMES'])
   arr=np.asarray(meta['train_predictions'][:,1],float); tag='rg12'
  else:
   from core import Anchor
   import pandas as pd
   train_df=ns['frames'].iloc[tr].copy()
   with threadpool_limits(limits=1):
    a=Anchor(historical=False).fit(train_df)
    anchor_tr=np.asarray(a.predict(train_df)[:,1],float)
   yr=Ytr.copy(); yr[:,1]=Ytr[:,1]/anchor_tr
   with threadpool_limits(limits=1): pred,meta=D_RAT.fit_predict(cfg_rat(),Xtr,yr,Xtr,seed=seed,feature_names=ns['NAMES'])
   arr=anchor_tr*np.asarray(meta['train_predictions'][:,1],float); tag='ratio32'
  selected=int(meta.get('selected_epochs',-1)); minimum=int(meta.get('minimum_inner_training_epochs',80))
  if selected<minimum or selected<80: raise ValueError(f'illegal epochs {selected}/{minimum}')
  if not np.isfinite(arr).all() or (arr<=0).any(): raise ValueError('invalid training predictions')
  rec={'fold':fold,'label':label,'tag':tag,'seed':seed,'rows':len(arr),'selected_epochs':selected,'actual_epochs':int(meta.get('actual_epochs',-1)),'minimum_epochs':minimum,'train_wmape':float(np.abs(Ytr[:,1]-arr).sum()/np.abs(Ytr[:,1]).sum()),'runtime_seconds':time.time()-t,'fitted_state_sha256':meta.get('fitted_state_sha256'),'training_data_sha256':meta.get('training_data_sha256'),'inner_indices_sha256':meta.get('inner_indices_sha256'),'curve':clean(meta.get('curve',[])),'inner':clean(meta.get('inner',{}))}
  return label,arr,rec,None
 except Exception as e:return label,None,None,f'{type(e).__name__}: {str(e)[:240]}'

def cached_valid(label,fold):
 if label.startswith('base_'):
  seed=int(label.split('_')[1]); return np.asarray(ns['cached_time']('base',seed,fold),float)
 if label.startswith('rg12_'):
  seed=int(label.split('_')[1]); p=CACHE/f'round21_rg12__{seed}__{fold}.npz'
  with np.load(p,allow_pickle=False) as z:return np.asarray(z['time'],float)
 p=CACHE/f'round25_ratio32__{RAT}__{fold}.npz'
 with np.load(p,allow_pickle=False) as z:return np.asarray(z['ratio'],float)*np.asarray(z['anchor_valid'],float)

def mdv2_parent(fold):
 return np.asarray(ns['MDV2'][fold],float)
def fit_gate(E,y):
 # Expert disagreement is the only gate feature. Strongly bounded and regularized.
 mean=E.mean(1); med=np.median(E,axis=1); sigma=E.std(1)
 center=float(np.median(sigma)); scale=float(np.median(np.abs(sigma-center))*1.4826)
 if not np.isfinite(scale) or scale<1e-8: scale=float(np.std(sigma));
 if not np.isfinite(scale) or scale<1e-8: scale=1.0
 z=(sigma-center)/scale
 # One scalar slope; intercept fixed at zero so alpha(.median sigma)=0.5.
 def alpha(b): return np.clip(0.5+0.15*np.tanh(b*z),0.35,0.65)
 def loss(b):
  a=alpha(float(b)); agg=(1-a)*mean+a*med
  return float(np.mean(np.abs(y-agg)))+10.0*float(b*b)/max(1,len(y))
 opt=minimize_scalar(loss,bounds=(-3.0,3.0),method='bounded',options={'xatol':1e-7})
 b=float(opt.x); a=alpha(b); agg=(1-a)*mean+a*med
 return {'slope':b,'alpha_min':float(a.min()),'alpha_max':float(a.max()),'alpha_mean':float(a.mean()),'sigma_center':center,'sigma_scale':scale,'train_objective':float(opt.fun),'train_wmape':float(np.abs(y-agg).sum()/np.abs(y).sum()),'train_aggregate':agg,'train_alpha':a,'train_sigma':sigma}, b

def score_fold(fold,train):
 # heldout expert predictions must come from frozen caches; no heldout fitting.
 valid=np.stack([cached_valid(l,fold) for l in LABELS],axis=1)
 tr=np.stack([train[l] for l in LABELS],axis=1); ytr=np.asarray(ns['Y'][ns['FOLDS'][fold][0],1],float); y=np.asarray(ns['Y'][ns['FOLDS'][fold][1],1],float)
 gate,b=fit_gate(tr,ytr)
 def apply(E):
  sigma=E.std(1); z=(sigma-gate['sigma_center'])/gate['sigma_scale']; a=np.clip(0.5+0.15*np.tanh(b*z),0.35,0.65); return (1-a)*E.mean(1)+a*np.median(E,axis=1),a,sigma
 agg_train,atr,sigtr=apply(tr); agg_valid,ava,sigva=apply(valid)
 md=mdv2_parent(fold); parent_r25=.5*md+.5*valid.mean(1); cand=.5*md+.5*agg_valid; base=.5*md+.5*ns['pred_of']([('base',s) for s in BASE],fold)
 ep=np.abs(y-parent_r25); ec=np.abs(y-cand); eb=np.abs(y-base); p25=float(ep.sum()/np.abs(y).sum()); c=float(ec.sum()/np.abs(y).sum()); b0=float(eb.sum()/np.abs(y).sum())
 gate_wmape_outer=float(np.abs(y-agg_valid).sum()/np.abs(y).sum())
 row={'fold':fold,'label':'variance_gate_r25','score_delta_vs_R25':50*(p25-c),'score_delta_vs_base6':50*(b0-c),'parent_R25_time_wmape':p25,'candidate_time_wmape':c,'base6_time_wmape':b0,'gate_train_wmape':gate['train_wmape'],'gate_outer_wmape':gate_wmape_outer,'train_outer_gap_wmape':gate_wmape_outer-gate['train_wmape'],'finite':bool(np.isfinite(cand).all()),'positive':bool((cand>0).all()),'count':len(y),'gate':{k:v for k,v in gate.items() if k not in ('train_aggregate','train_alpha','train_sigma')},'selected_epochs':{l:train[l+'_meta']['selected_epochs'] for l in LABELS}}
 return row, {'fold':fold,'labels':LABELS,'gate':row['gate'],'train_alpha_quantiles':np.quantile(atr,[0,.25,.5,.75,1]).tolist(),'valid_alpha_quantiles':np.quantile(ava,[0,.25,.5,.75,1]).tolist(),'selected_epochs':row['selected_epochs']}

def main():
 say(f'ROUND27 start variance gate parent=R25 workers={ns["WORKERS"]} comparison=LOCAL_R25_AND_BASE6_ONLY')
 allrows=[]; curves={}; errors=[]
 for fold in FOLDS:
  jobs=[(l,fold) for l in LABELS]; trpred={}; metas={}
  # Keep fold-local models separated; all labels are outer-training-only.
  with ThreadPoolExecutor(max_workers=min(len(jobs),max(1,int(ns['WORKERS']))) ) as ex:
   fs=[ex.submit(fit_component,l,fold) for l,_ in jobs]
   for fut in as_completed(fs):
    label,arr,meta,err=fut.result()
    if err: errors.append([label,fold,err]); say(f'ROUND27 FIT-FAIL {fold} {label} {err}')
    else: trpred[label]=arr; metas[label]=meta; say(f'ROUND27 fit ok {fold} {label} epochs={meta["selected_epochs"]} train_wmape={meta["train_wmape"]:.6f}')
  if errors: raise RuntimeError(str(errors))
  # Attach metadata for score output.
  for l in LABELS: trpred[l+'_meta']=metas[l]
  row,curve=score_fold(fold,trpred); allrows.append(row); curves[fold]=curve
  say(f'ROUND27 {fold} delta_R25={row["score_delta_vs_R25"]:+.9f} delta_base6={row["score_delta_vs_base6"]:+.9f} train_outer_gap={row["train_outer_gap_wmape"]:+.9f} alpha={row["gate"]["alpha_min"]:.3f}-{row["gate"]["alpha_max"]:.3f}')
 CURVES.write_text(json.dumps(curves,ensure_ascii=False,indent=2),encoding='utf-8')
 ds25=[r['score_delta_vs_R25'] for r in allrows]; ds6=[r['score_delta_vs_base6'] for r in allrows]
 result={'round':27,'proposal':str(R/'ROUND27_VARIANCE_GATE_PROPOSAL.json'),'rows':allrows,'summary':{'vs_R25':{'fold_deltas':ds25,'mean':float(np.mean(ds25)),'worst_fold':float(min(ds25)),'all_fold_positive':bool(all(x>0 for x in ds25))},'vs_base6':{'fold_deltas':ds6,'mean':float(np.mean(ds6)),'worst_fold':float(min(ds6)),'all_fold_positive':bool(all(x>0 for x in ds6))}},'curve_artifact':str(CURVES),'comparison_boundary':'LOCAL ONLY: exact held-out development-fold Time WMAPE deltas vs R25 and frozen T2 base6; no official score/test labels.','no_test_labels':True,'no_official_score':True,'no_rl':True,'no_zip':True,'fixed_gate_before_scoring':True,'formula':'R25 fixed portfolio with expert mean replaced by bounded variance gate (0.35-0.65 mean/median mixture)','errors':errors}
 OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 say(f'ROUND27 summary vs_R25={ds25} mean={np.mean(ds25):+.9f}; vs_base6={ds6} mean={np.mean(ds6):+.9f}; no ZIP')
if __name__=='__main__': main()

