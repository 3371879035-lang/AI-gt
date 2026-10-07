from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, hashlib, numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(r'D:\AI+钢铁\research\overnight_20260929'); CACHE=ROOT/'pool'; LOG=ROOT/'round28b_stdout.log'; OUT=ROOT/'round28b_orthogonal_state_residual.json'
SRC=Path(r'D:\AI+钢铁\work\repro\overnight.py'); ns={'__name__':'round28b_orthogonal_state_residual'}; exec(compile(SRC.read_text(encoding='utf-8').split('T0 = time.time()')[0],str(SRC),'exec'),ns)
from core import Anchor
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
import warnings; warnings.filterwarnings('ignore',category=ConvergenceWarning)
FOLDS=('dev0','dev1','dev2'); SEEDS=(260963,260964); SHRINK=.25; BASE_SEEDS=(260927,260928,260931,260932,260933,260934); RG_SEEDS=(260957,260958); R25_SEED=260960
FEATURE_NAMES=list(ns['NAMES'])
def say(s): print(s,flush=True); LOG.open('a',encoding='utf-8').write(s+'\n')
def safe_div(a,b):
 a=np.asarray(a,float); b=np.asarray(b,float); scale=np.nanmedian(np.abs(b)); eps=max(1e-6,1e-3*scale); return a/(b+np.where(b>=0,eps,-eps))
def state_features(train_df, apply_df):
 tr=train_df[FEATURE_NAMES].to_numpy(float); va=apply_df[FEATURE_NAMES].to_numpy(float)
 med=np.median(tr,axis=0); q1=np.quantile(tr,.25,axis=0); q3=np.quantile(tr,.75,axis=0); iqr=np.maximum(q3-q1,1e-6)
 def robust(x): return np.clip((x-med)/iqr,-6,6)
 ztr=robust(tr); zva=robust(va)
 ranks_tr=[]; ranks_va=[]
 for j in range(tr.shape[1]):
  s=np.sort(tr[:,j]); ranks_tr.append((np.searchsorted(s,tr[:,j],side='right')+.5)/len(s)); ranks_va.append((np.searchsorted(s,va[:,j],side='right')+.5)/len(s))
 rtr=np.asarray(ranks_tr).T; rva=np.asarray(ranks_va).T
 idx={n:i for i,n in enumerate(FEATURE_NAMES)}
 def raw_ratio(x):
  def g(a,b): return safe_div(x[:,idx[a]],x[:,idx[b]])
  return np.c_[g('air_volume','oxygen'),g('hot_air_press','furnace_top_press'),g('furnace_throat_temp','hot_air_temp'),g('coal_rate','coke_rate'),g('total_press_diff','lower_press_diff'),g('lower_press_diff','upper_press_diff'),g('furnace_top_temp_avg','furnace_throat_temp'),g('air_volume','fuel_rate'),g('air_speed','air_volume'),g('all_quality','consumption')]
 qtr=raw_ratio(tr); qva=raw_ratio(va); qm=np.median(qtr,axis=0); qq=np.maximum(np.quantile(qtr,.75,axis=0)-np.quantile(qtr,.25,axis=0),1e-6)
 qtr=np.clip((qtr-qm)/qq,-8,8); qva=np.clip((qva-qm)/qq,-8,8)
 # rank-state plus robust physics ratios and low-order rank interactions
 ftr=np.c_[ztr,rtr,qtr,rtr[:,[1,2,3,5]]*rtr[:,[2,3,5,6]]]
 fva=np.c_[zva,rva,qva,rva[:,[1,2,3,5]]*rva[:,[2,3,5,6]]]
 return np.nan_to_num(ftr,nan=0.,posinf=8.,neginf=-8.),np.nan_to_num(fva,nan=0.,posinf=8.,neginf=-8.)
def parent_r25(fold):
 md=np.asarray(ns['MDV2'][fold],float); parents=[np.asarray(ns['cached_time']('base',s,fold),float) for s in BASE_SEEDS]
 rg=[]
 for s in RG_SEEDS:
  with np.load(CACHE/f'round21_rg12__{s}__{fold}.npz') as z: rg.append(np.asarray(z['time'],float))
 with np.load(CACHE/f'round25_ratio32__{R25_SEED}__{fold}.npz') as z: rg.append(np.asarray(z['anchor_valid'],float)*np.asarray(z['ratio'],float))
 return .5*md+.5*np.mean(parents+rg,axis=0)
def fit_one(job):
 fold,kind,seed=job; tr,va=ns['FOLDS'][fold]; train_df=ns['frames'].iloc[tr].copy(); valid_df=ns['frames'].iloc[va].copy();
 try:
  ftr,fva=state_features(train_df,valid_df); anchor=Anchor(historical=False).fit(train_df); atr=np.asarray(anchor.predict(train_df)[:,1],float); ava=np.asarray(anchor.predict(valid_df)[:,1],float); ytr=np.asarray(ns['Y'][tr,1],float); yva=np.asarray(ns['Y'][va,1],float); target=ytr-atr
  if kind=='huber_state': model=HistGradientBoostingRegressor(loss='absolute_error',max_iter=160,max_leaf_nodes=7,min_samples_leaf=30,learning_rate=.04,l2_regularization=2.0,random_state=seed)
  else: model=ExtraTreesRegressor(n_estimators=96,max_depth=5,min_samples_leaf=24,max_features=.6,random_state=seed,n_jobs=1)
  with threadpool_limits(limits=1): model.fit(ftr,target)
  ptr=np.asarray(model.predict(ftr),float); pva=np.asarray(model.predict(fva),float); parent=parent_r25(fold); cand=parent+SHRINK*pva; ep=np.abs(yva-parent); ec=np.abs(yva-cand); pw=float(ep.sum()/np.abs(yva).sum()); cw=float(ec.sum()/np.abs(yva).sum());
  trmae=float(np.abs(target-ptr).mean()); ovmae=float(np.abs((yva-ava)-pva).mean()); meta={'kind':kind,'seed':seed,'fold':fold,'rows_train':len(tr),'rows_valid':len(va),'feature_count':int(ftr.shape[1]),'train_residual_mae':trmae,'outer_residual_mae':ovmae,'train_outer_gap':ovmae-trmae,'model_iterations':int(getattr(model,'n_iter_',getattr(model,'n_estimators',-1))),'finite':bool(np.isfinite(cand).all()),'positive':bool((cand>0).all()),'score_delta_vs_r25':50*(pw-cw),'mae_delta_vs_r25':float(ec.mean()-ep.mean()),'parent_time_wmape':pw,'candidate_time_wmape':cw,'score_delta_vs_base6':None}
  return meta,True
 except Exception as e: return {'kind':kind,'seed':seed,'fold':fold,'error':f'{type(e).__name__}: {str(e)[:300]}'},False
say(f'ROUND28B start structures=huber_state,extra_state shrink={SHRINK} seeds={SEEDS} comparison=LOCAL_R25_PARENT_ONLY')
jobs=[(f,k,s) for k,s in zip(('huber_state','extra_state'),SEEDS) for f in FOLDS]; rows=[]
with ThreadPoolExecutor(max_workers=min(len(jobs),int(ns['WORKERS']))) as ex:
 for row,ok in ex.map(fit_one,jobs): rows.append(row); say('ROUND28B fit '+json.dumps(row,ensure_ascii=False))
summary={}
for k in ('huber_state','extra_state'):
 rr=[r for r in rows if r.get('kind')==k and 'score_delta_vs_r25' in r]; ds=[r['score_delta_vs_r25'] for r in rr]; summary[k]={'seed':next((r['seed'] for r in rr),None),'fold_deltas_vs_r25':ds,'mean_vs_r25':float(np.mean(ds)) if ds else None,'worst_fold_vs_r25':float(min(ds)) if ds else None,'all_fold_positive_vs_r25':bool(ds and all(x>0 for x in ds)),'valid':bool(rr and all(r['finite'] and r['positive'] for r in rr)),'train_outer_gaps':[r['train_outer_gap'] for r in rr],'iterations':[r['model_iterations'] for r in rr]}
for r in rows:
 if 'score_delta_vs_r25' in r: say(f'ROUND28B {r["kind"]} {r["fold"]} delta_r25={r["score_delta_vs_r25"]:+.9f} train_outer_gap={r["train_outer_gap"]:+.9f} iter={r["model_iterations"]}')
res={'round':'28B','proposal':str(ROOT/'ROUND28B_PROPOSAL.json'),'rows':rows,'summary':summary,'shrink':SHRINK,'comparison_boundary':'LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen Round25 parent; no test labels or official score.','no_test_labels_for_fitting':True,'no_rl':True,'no_zip':True,'no_official_score':True}
OUT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); say('ROUND28B done; no candidate ZIP created')
