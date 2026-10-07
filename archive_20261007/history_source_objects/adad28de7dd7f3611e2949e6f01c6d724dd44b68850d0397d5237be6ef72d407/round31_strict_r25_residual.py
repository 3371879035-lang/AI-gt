from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import importlib.util, json, hashlib, numpy as np, warnings
from threadpoolctl import threadpool_limits
ROOT=Path(r'D:\AI+钢铁\research\overnight_20260929'); CACHE=ROOT/'pool'; LOG=ROOT/'round31_stdout.log'; OUT=ROOT/'round31_strict_r25_residual.json'; SRC=Path(r'D:\AI+钢铁\work\repro\overnight.py'); ns={'__name__':'round31_strict_r25_residual'}; exec(compile(SRC.read_text(encoding='utf-8').split('T0 = time.time()')[0],str(SRC),'exec'),ns)
from core import Anchor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, HuberRegressor
warnings.filterwarnings('ignore')
# Parent component modules: base uses frozen structural distribution; rg12 uses its registered residual-gate module; ratio32 uses min-epoch patch.
def loadmod(name,path):
 sp=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
R=loadmod('r31_rg',ROOT/'distribution_residual_gate.py'); Q=loadmod('r31_ratio',ROOT/'distribution_min_epoch.py')
FOLDS=('dev0','dev1','dev2'); BASE_SEEDS=(260927,260928,260931,260932,260933,260934); RG_SEEDS=(260957,260958); RATIO_SEED=260960; SPECS=(('bounded_log_ridge',260971,.05),('bounded_relative_huber',260972,.10)); NAMES=list(ns['NAMES'])
def say(s): print(s,flush=True); LOG.open('a',encoding='utf-8').write(s+'\n')
def rg_cfg():
 r=json.loads(json.dumps(ns['BASE'])); r.update({'target_scope':'time','mode':'median_mae','width':12,'depth':2,'backbone':'additive','pair_names':json.loads(json.dumps(ns['P0'])),'interaction_kind':'residual_gate','min_epochs':max(80,int(r.get('min_epochs',80))),'epochs':max(240,int(r.get('epochs',240)))}); return r
def ratio_cfg():
 r=json.loads(json.dumps(ns['BASE'])); r.update({'target_scope':'time','mode':'median_mae','width':32,'depth':2,'backbone':'additive','pair_names':json.loads(json.dumps(ns['P0'])),'interaction_kind':'product_augmented','min_epochs':max(80,int(r.get('min_epochs',80))),'epochs':max(240,int(r.get('epochs',240)))}); return r
def fit_parent(fold):
 tr,va=ns['FOLDS'][fold]; dftr=ns['frames'].iloc[tr].copy(); dfva=ns['frames'].iloc[va].copy(); Xtr=ns['X'][tr]; Xva=ns['X'][va]; Ytr=ns['Y'][tr];
 # MDV2 is generated fold-locally from the declared Anchor ancestry; it is one parent component, not a residual substitute.
 anchor=Anchor(historical=False).fit(dftr); mdtr=np.asarray(anchor.predict(dftr)[:,1],float); mdva=np.asarray(anchor.predict(dfva)[:,1],float)
 train_parts=[mdtr]; valid_parts=[mdva]; epochs={'mdv2_anchor':'fold_local_core.Anchor'}
 for s in BASE_SEEDS:
  with threadpool_limits(limits=1): pred,meta=ns['D'].fit_predict(ns['BASE'],Xtr,Ytr,Xva,seed=s,feature_names=ns['NAMES'])
  train_parts.append(np.asarray(meta['train_predictions'][:,1],float)); valid_parts.append(np.asarray(pred[:,1],float)); epochs[f'base_{s}']={'selected_epochs':int(meta.get('selected_epochs',-1)),'minimum_epochs':int(meta.get('minimum_inner_training_epochs',ns['BASE'].get('min_epochs',-1)))}
 for s in RG_SEEDS:
  with threadpool_limits(limits=1): pred,meta=R.fit_predict(rg_cfg(),Xtr,Ytr,Xva,seed=s,feature_names=ns['NAMES'])
  train_parts.append(np.asarray(meta['train_predictions'][:,1],float)); valid_parts.append(np.asarray(pred[:,1],float)); epochs[f'rg12_{s}']={'selected_epochs':int(meta.get('selected_epochs',-1)),'minimum_epochs':int(meta.get('minimum_inner_training_epochs',rg_cfg().get('min_epochs',-1)))}
 yratio=Ytr.copy(); yratio[:,1]=Ytr[:,1]/np.clip(mdtr,1e-6,None)
 with threadpool_limits(limits=1): pred,meta=Q.fit_predict(ratio_cfg(),Xtr,yratio,Xva,seed=RATIO_SEED,feature_names=ns['NAMES'])
 train_parts.append(mdtr*np.asarray(meta['train_predictions'][:,1],float)); valid_parts.append(mdva*np.asarray(pred[:,1],float)); epochs[f'ratio32_{RATIO_SEED}']={'selected_epochs':int(meta.get('selected_epochs',-1)),'minimum_epochs':int(meta.get('minimum_inner_training_epochs',ratio_cfg().get('min_epochs',-1)))}
 ptrain=.5*mdtr+.5*np.mean(np.asarray(train_parts[1:]),axis=0); pvalid=.5*mdva+.5*np.mean(np.asarray(valid_parts[1:]),axis=0)
 if not np.isfinite(ptrain).all() or not np.isfinite(pvalid).all() or (ptrain<=0).any() or (pvalid<=0).any(): raise ValueError('invalid parent component')
 np.savez_compressed(CACHE/f'round31_parent__{fold}.npz',parent_train=ptrain,parent_valid=pvalid,mdv2_train=mdtr,mdv2_valid=mdva,selected_epochs=np.asarray([v.get('selected_epochs',-1) if isinstance(v,dict) else -1 for v in epochs.values()],int))
 return fold,{'parent_train':ptrain,'parent_valid':pvalid,'anchor_train':mdtr,'anchor_valid':mdva,'epochs':epochs,'train_rows':len(tr),'valid_rows':len(va)}
def fit_residual(args):
 fold,kind,seed,shrink,parent_info=args; tr,va=ns['FOLDS'][fold]; trdf=ns['frames'].iloc[tr].copy(); vadf=ns['frames'].iloc[va].copy(); rawtr=trdf[NAMES].to_numpy(float); rawva=vadf[NAMES].to_numpy(float); ptrain=parent_info['parent_train']; pvalid=parent_info['parent_valid']; atr=parent_info['anchor_train']; ava=parent_info['anchor_valid']; ytr=np.asarray(ns['Y'][tr,1],float); yva=np.asarray(ns['Y'][va,1],float)
 scaler=StandardScaler().fit(rawtr); ztr=np.clip(scaler.transform(rawtr),-5,5); zva=np.clip(scaler.transform(rawva),-5,5); ftr=np.c_[ztr,np.log(np.clip(ptrain,1e-6,None)),np.log(np.clip(ptrain/np.clip(atr,1e-6,None),1e-6,None))]; fva=np.c_[zva,np.log(np.clip(pvalid,1e-6,None)),np.log(np.clip(pvalid/np.clip(ava,1e-6,None),1e-6,None))]
 if kind=='bounded_log_ridge': target=np.log(np.clip(ytr,1e-6,None)/np.clip(ptrain,1e-6,None)); model=Ridge(alpha=50.0)
 else: target=(ytr-ptrain)/np.clip(ptrain,1e-6,None); model=HuberRegressor(epsilon=1.35,alpha=.05,max_iter=200)
 with threadpool_limits(limits=1): model.fit(ftr,target)
 ptr=np.asarray(model.predict(ftr),float); pva=np.asarray(model.predict(fva),float)
 if kind=='bounded_log_ridge': cand=pvalid*np.exp(np.clip(shrink*pva,-.10,.10))
 else: cand=pvalid*(1+np.clip(shrink*pva,-.10,.10))
 ep=np.abs(yva-pvalid); ec=np.abs(yva-cand); pw=float(ep.sum()/np.abs(yva).sum()); cw=float(ec.sum()/np.abs(yva).sum()); trmae=float(np.abs(target-ptr).mean()); outer_target=np.log(np.clip(yva,1e-6,None)/np.clip(ava,1e-6,None)) if kind=='bounded_log_ridge' else (yva-ava)/np.clip(ava,1e-6,None); ovmae=float(np.abs(outer_target-pva).mean())
 return {'fold':fold,'kind':kind,'seed':seed,'shrink':shrink,'score_delta_time_vs_r25':50*(pw-cw),'score_delta_total_vs_r25':50*(pw-cw),'mae_delta_vs_r25':float(ec.mean()-ep.mean()),'parent_time_wmape':pw,'candidate_time_wmape':cw,'train_target_mae':trmae,'outer_target_mae':ovmae,'train_outer_gap':ovmae-trmae,'model_iterations':int(getattr(model,'n_iter_',-1) or -1),'finite':bool(np.isfinite(cand).all()),'positive':bool((cand>0).all()),'count':len(yva)}
say(f'ROUND31 start strict parent refits folds={FOLDS} nine_components=MDV2+6base+2rg12+ratio32 specs={SPECS} comparison=LOCAL_R25_PARENT_ONLY Iron=INHERITED_EXACT')
parent_infos={}; parent_meta={}
with ThreadPoolExecutor(max_workers=1) as ex:
 for fold,info in ex.map(fit_parent,FOLDS): parent_infos[fold]=info; parent_meta[fold]={'train_rows':info['train_rows'],'valid_rows':info['valid_rows'],'epochs':info['epochs']}; say(f'ROUND31 parent {fold} complete epochs={info["epochs"]}')
rows=[]
with ThreadPoolExecutor(max_workers=min(6,int(ns['WORKERS']))) as ex:
 for row in ex.map(fit_residual,[(f,k,s,sh,parent_infos[f]) for k,s,sh in SPECS for f in FOLDS]): rows.append(row); say('ROUND31 residual '+json.dumps(row,ensure_ascii=False))
summary={}
for k,s,sh in SPECS:
 rr=[r for r in rows if r['kind']==k]; ds=[r['score_delta_time_vs_r25'] for r in rr]; summary[k]={'seed':s,'shrink':sh,'fold_time_deltas_vs_r25':ds,'fold_total_deltas_vs_r25':ds,'mean_time_delta_vs_r25':float(np.mean(ds)),'worst_fold':float(min(ds)),'all_fold_positive':bool(all(x>0 for x in ds)),'valid':bool(all(r['finite'] and r['positive'] for r in rr)),'train_outer_gaps':[r['train_outer_gap'] for r in rr],'iterations':[r['model_iterations'] for r in rr]}
for r in rows: say(f'ROUND31 {r["kind"]} {r["fold"]} time_delta={r["score_delta_time_vs_r25"]:+.9f} total_delta={r["score_delta_total_vs_r25"]:+.9f} gap={r["train_outer_gap"]:+.9f}')
res={'round':'31','proposal':str(ROOT/'ROUND31_PROPOSAL.json'),'parent_meta':parent_meta,'rows':rows,'summary':summary,'parent_formula':'0.5*MDV2 + 0.5*mean(6 base + rg12_260957 + rg12_260958 + ratio32_260960)','comparison_boundary':'LOCAL ONLY: exact held-out development-fold Time and total deltas versus frozen R25. All parent components refit outer-train-only; Iron unchanged/inherited. No test labels or official score.','no_test_labels_for_fitting':True,'no_rl':True,'no_zip':True,'no_official_score':True}
OUT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); say('ROUND31 done; no candidate ZIP created')


