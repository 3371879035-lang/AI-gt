from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(r'D:\AI+钢铁\research\overnight_20260929'); CACHE=ROOT/'pool'; LOG=ROOT/'round29b_stdout.log'; OUT=ROOT/'round29b_regime_residual.json'; SRC=Path(r'D:\AI+钢铁\work\repro\overnight.py'); ns={'__name__':'round29b_regime_residual'}; exec(compile(SRC.read_text(encoding='utf-8').split('T0 = time.time()')[0],str(SRC),'exec'),ns)
from core import Anchor
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge, HuberRegressor
import warnings; warnings.filterwarnings('ignore')
FOLDS=('dev0','dev1','dev2'); SPECS=(('regime_ridge',260965),('regime_huber',260966)); SHRINK=.2; K=3; BASE=(260927,260928,260931,260932,260933,260934); RG=(260957,260958); R25=260960; NAMES=list(ns['NAMES'])
def say(s): print(s,flush=True); LOG.open('a',encoding='utf-8').write(s+'\n')
def parent_r25(fold):
 md=np.asarray(ns['MDV2'][fold],float); vals=[np.asarray(ns['cached_time']('base',s,fold),float) for s in BASE]
 for s in RG:
  with np.load(CACHE/f'round21_rg12__{s}__{fold}.npz') as z: vals.append(np.asarray(z['time'],float))
 with np.load(CACHE/f'round25_ratio32__{R25}__{fold}.npz') as z: vals.append(np.asarray(z['anchor_valid'],float)*np.asarray(z['ratio'],float))
 return .5*md+.5*np.mean(vals,axis=0)
def one(job):
 fold,kind,seed=job; tr,va=ns['FOLDS'][fold]; trdf=ns['frames'].iloc[tr].copy(); vadf=ns['frames'].iloc[va].copy(); Xtr=trdf[NAMES].to_numpy(float); Xva=vadf[NAMES].to_numpy(float); ytr=np.asarray(ns['Y'][tr,1],float); yva=np.asarray(ns['Y'][va,1],float)
 try:
  scaler=StandardScaler().fit(Xtr); Ztr=np.clip(scaler.transform(Xtr),-5,5); Zva=np.clip(scaler.transform(Xva),-5,5); km=KMeans(n_clusters=K,n_init=10,random_state=seed).fit(Ztr); ctr=km.labels_; cva=km.predict(Zva); anchor=Anchor(historical=False).fit(trdf); atr=np.asarray(anchor.predict(trdf)[:,1],float); ava=np.asarray(anchor.predict(vadf)[:,1],float); target=ytr-atr; ptr=np.zeros(len(tr)); pva=np.zeros(len(va)); iters=[]; sizes=[]
  for c in range(K):
   ix=ctr==c; jx=cva==c; sizes.append(int(ix.sum()))
   if not ix.any(): raise ValueError('empty cluster')
   if kind=='regime_ridge': model=Ridge(alpha=50.0)
   else: model=HuberRegressor(epsilon=1.35,alpha=.01,max_iter=200)
   with threadpool_limits(limits=1): model.fit(Ztr[ix],target[ix])
   ptr[ix]=model.predict(Ztr[ix]);
   if jx.any(): pva[jx]=model.predict(Zva[jx])
   iters.append(int(getattr(model,'n_iter_',-1) or -1))
  parent=parent_r25(fold); cand=parent+SHRINK*pva; ep=np.abs(yva-parent); ec=np.abs(yva-cand); pw=float(ep.sum()/np.abs(yva).sum()); cw=float(ec.sum()/np.abs(yva).sum()); trmae=float(np.abs(target-ptr).mean()); ovmae=float(np.abs((yva-ava)-pva).mean()); return {'fold':fold,'kind':kind,'seed':seed,'score_delta_vs_r25':50*(pw-cw),'mae_delta_vs_r25':float(ec.mean()-ep.mean()),'parent_time_wmape':pw,'candidate_time_wmape':cw,'train_residual_mae':trmae,'outer_residual_mae':ovmae,'train_outer_gap':ovmae-trmae,'cluster_sizes':sizes,'model_iterations':iters,'finite':bool(np.isfinite(cand).all()),'positive':bool((cand>0).all()),'count':len(yva)},True
 except Exception as e: return {'fold':fold,'kind':kind,'seed':seed,'error':f'{type(e).__name__}: {str(e)[:300]}'},False
say(f'ROUND29B start K={K} shrink={SHRINK} specs={SPECS} comparison=LOCAL_R25_PARENT_ONLY')
rows=[]
with ThreadPoolExecutor(max_workers=min(6,int(ns['WORKERS']))) as ex:
 for row,ok in ex.map(one,[(f,k,s) for k,s in SPECS for f in FOLDS]): rows.append(row); say('ROUND29B fit '+json.dumps(row,ensure_ascii=False))
summary={}
for kind,seed in SPECS:
 rr=[r for r in rows if r.get('kind')==kind and 'score_delta_vs_r25' in r]; ds=[r['score_delta_vs_r25'] for r in rr]; summary[kind]={'seed':seed,'fold_deltas_vs_r25':ds,'mean_vs_r25':float(np.mean(ds)) if ds else None,'worst_fold_vs_r25':float(min(ds)) if ds else None,'all_fold_positive_vs_r25':bool(ds and all(x>0 for x in ds)),'valid':bool(rr and all(r['finite'] and r['positive'] for r in rr)),'train_outer_gaps':[r['train_outer_gap'] for r in rr],'cluster_sizes':[r['cluster_sizes'] for r in rr],'iterations':[r['model_iterations'] for r in rr]}
for r in rows:
 if 'score_delta_vs_r25' in r: say(f'ROUND29B {r["kind"]} {r["fold"]} delta={r["score_delta_vs_r25"]:+.9f} gap={r["train_outer_gap"]:+.9f} clusters={r["cluster_sizes"]}')
res={'round':'29B','proposal':str(ROOT/'ROUND29B_PROPOSAL.json'),'rows':rows,'summary':summary,'clusters':K,'shrink':SHRINK,'comparison_boundary':'LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen Round25 parent; no test labels or official score.','no_test_labels_for_fitting':True,'no_rl':True,'no_zip':True,'no_official_score':True}
OUT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); say('ROUND29B done; no candidate ZIP created')

