from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(r'D:\AI+钢铁\research\overnight_20260929'); CACHE=ROOT/'pool'; LOG=ROOT/'round30_stdout.log'; OUT=ROOT/'round30_terminal_residual.json'; SRC=Path(r'D:\AI+钢铁\work\repro\overnight.py'); ns={'__name__':'round30_terminal_residual'}; exec(compile(SRC.read_text(encoding='utf-8').split('T0 = time.time()')[0],str(SRC),'exec'),ns)
from core import Anchor
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
import warnings; warnings.filterwarnings('ignore')
FOLDS=('dev0','dev1','dev2'); SPECS=(('log_ratio_hgb',260967,.10),('relative_huber',260968,.15)); BASE=(260927,260928,260931,260932,260933,260934); RG=(260957,260958); R25=260960; NAMES=list(ns['NAMES'])
def say(s): print(s,flush=True); LOG.open('a',encoding='utf-8').write(s+'\n')
def parent_r25(fold):
 md=np.asarray(ns['MDV2'][fold],float); vals=[np.asarray(ns['cached_time']('base',s,fold),float) for s in BASE]
 for s in RG:
  with np.load(CACHE/f'round21_rg12__{s}__{fold}.npz') as z: vals.append(np.asarray(z['time'],float))
 with np.load(CACHE/f'round25_ratio32__{R25}__{fold}.npz') as z: vals.append(np.asarray(z['anchor_valid'],float)*np.asarray(z['ratio'],float))
 return .5*md+.5*np.mean(vals,axis=0)
def one(job):
 fold,kind,seed,shrink=job; tr,va=ns['FOLDS'][fold]; trdf=ns['frames'].iloc[tr].copy(); vadf=ns['frames'].iloc[va].copy(); Xtr=trdf[NAMES].to_numpy(float); Xva=vadf[NAMES].to_numpy(float); ytr=np.asarray(ns['Y'][tr,1],float); yva=np.asarray(ns['Y'][va,1],float)
 try:
  scaler=StandardScaler().fit(Xtr); ztr=np.clip(scaler.transform(Xtr),-5,5); zva=np.clip(scaler.transform(Xva),-5,5); anchor=Anchor(historical=False).fit(trdf); atr=np.asarray(anchor.predict(trdf)[:,1],float); ava=np.asarray(anchor.predict(vadf)[:,1],float); ftr=np.c_[ztr,np.log(np.clip(atr,1e-6,None))]; fva=np.c_[zva,np.log(np.clip(ava,1e-6,None))]
  if kind=='log_ratio_hgb': target=np.log(np.clip(ytr,1e-6,None)/np.clip(atr,1e-6,None)); model=HistGradientBoostingRegressor(loss='absolute_error',max_leaf_nodes=5,max_iter=100,min_samples_leaf=40,learning_rate=.03,l2_regularization=3.0,random_state=seed)
  else: target=(ytr-atr)/np.clip(atr,1e-6,None); model=HuberRegressor(epsilon=1.35,alpha=.03,max_iter=200)
  with threadpool_limits(limits=1): model.fit(ftr,target)
  ptr=np.asarray(model.predict(ftr),float); pva=np.asarray(model.predict(fva),float); parent=parent_r25(fold); disagreement=np.log(np.clip(parent,1e-6,None)/np.clip(ava,1e-6,None)); gate=1+.5*np.tanh(disagreement)
  if kind=='log_ratio_hgb': cand=parent*np.exp(np.clip(shrink*gate*pva,-.15,.15))
  else: cand=parent+shrink*gate*ava*pva
  ep=np.abs(yva-parent); ec=np.abs(yva-cand); pw=float(ep.sum()/np.abs(yva).sum()); cw=float(ec.sum()/np.abs(yva).sum()); trmae=float(np.abs(target-ptr).mean()); ovtarget=np.log(np.clip(yva,1e-6,None)/np.clip(ava,1e-6,None)) if kind=='log_ratio_hgb' else (yva-ava)/np.clip(ava,1e-6,None); ovmae=float(np.abs(ovtarget-pva).mean()); return {'fold':fold,'kind':kind,'seed':seed,'shrink':shrink,'score_delta_time_vs_r25':50*(pw-cw),'score_delta_total_vs_r25':50*(pw-cw),'mae_delta_vs_r25':float(ec.mean()-ep.mean()),'parent_time_wmape':pw,'candidate_time_wmape':cw,'train_target_mae':trmae,'outer_target_mae':ovmae,'train_outer_gap':ovmae-trmae,'gate_min':float(gate.min()),'gate_max':float(gate.max()),'model_iterations':int(getattr(model,'n_iter_',getattr(model,'max_iter',-1)) or -1),'finite':bool(np.isfinite(cand).all()),'positive':bool((cand>0).all()),'count':len(yva)},True
 except Exception as e: return {'fold':fold,'kind':kind,'seed':seed,'shrink':shrink,'error':f'{type(e).__name__}: {str(e)[:300]}'},False
say(f'ROUND30 start Time-only terminal residual review specs={[(k,s,sh) for k,s,sh in SPECS]} comparison=LOCAL_R25_PARENT_ONLY Iron=INHERITED_EXACT')
rows=[]
with ThreadPoolExecutor(max_workers=min(6,int(ns['WORKERS']))) as ex:
 for row,ok in ex.map(one,[(f,k,s,sh) for k,s,sh in SPECS for f in FOLDS]): rows.append(row); say('ROUND30 fit '+json.dumps(row,ensure_ascii=False))
summary={}
for kind,seed,sh in SPECS:
 rr=[r for r in rows if r.get('kind')==kind and 'score_delta_time_vs_r25' in r]; ds=[r['score_delta_time_vs_r25'] for r in rr]; summary[kind]={'seed':seed,'shrink':sh,'fold_time_deltas_vs_r25':ds,'fold_total_deltas_vs_r25':ds,'mean_time_delta_vs_r25':float(np.mean(ds)) if ds else None,'worst_fold_time_delta_vs_r25':float(min(ds)) if ds else None,'all_fold_positive':bool(ds and all(x>0 for x in ds)),'valid':bool(rr and all(r['finite'] and r['positive'] for r in rr)),'train_outer_gaps':[r['train_outer_gap'] for r in rr],'iterations':[r['model_iterations'] for r in rr]}
for r in rows:
 if 'score_delta_time_vs_r25' in r: say(f'ROUND30 {r["kind"]} {r["fold"]} time_delta={r["score_delta_time_vs_r25"]:+.9f} total_delta={r["score_delta_total_vs_r25"]:+.9f} gap={r["train_outer_gap"]:+.9f} gate=({r["gate_min"]:.4f},{r["gate_max"]:.4f})')
res={'round':'30','proposal':str(ROOT/'ROUND30_PROPOSAL.json'),'rows':rows,'summary':summary,'parent':'Round25 fixed Time + exact Iron inheritance','comparison_boundary':'LOCAL ONLY: exact held-out development-fold Time and total score deltas versus frozen Round25; Iron column inherited exactly; no test labels or official score.','no_test_labels_for_fitting':True,'no_rl':True,'no_zip':True,'no_official_score':True}
OUT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); say('ROUND30 done; no candidate ZIP created')
