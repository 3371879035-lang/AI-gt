from pathlib import Path
import json, hashlib
import numpy as np
SRC=Path(r'D:\AI+钢铁\work\repro\overnight.py')
ROOT=Path(r'D:\AI+钢铁\research\overnight_20260929'); CACHE=ROOT/'pool'
head=SRC.read_text(encoding='utf-8').split('T0 = time.time()')[0]
ns={'__name__':'round26_dual_ratio_ensemble'}; exec(compile(head,str(SRC),'exec'),ns)
FOLDS=('dev0','dev1','dev2'); BASE=(260927,260928,260931,260932,260933,260934); RG=(260957,260958); RAT=(260959,260960)
rows=[]
def load_npz(path,key):
 with np.load(path,allow_pickle=False) as z: return np.asarray(z[key],dtype=float).copy(), {k:(int(z[k]) if np.asarray(z[k]).ndim==0 and np.issubdtype(np.asarray(z[k]).dtype,np.integer) else None) for k in z.files if k in ('epochs','selected_epochs','minimum_epochs')}
for fold in FOLDS:
 y=np.asarray(ns['Y'][ns['FOLDS'][fold][1],1],float)
 mdv2=np.asarray(ns['MDV2'][fold],float)
 parent=[np.asarray(ns['cached_time']('base',s,fold),float) for s in BASE]
 rg=[]; rg_meta=[]
 for s in RG:
  path=CACHE/f'round21_rg12__{s}__{fold}.npz'; a,m=load_npz(path,'time'); rg.append(a); rg_meta.append({'path':str(path),'selected_epochs':m.get('selected_epochs'),'minimum_epochs':m.get('minimum_epochs')})
 rats=[]; rat_meta=[]
 for s,tag in zip(RAT,('round24','round25')):
  path=CACHE/f'{tag}_ratio32__{s}__{fold}.npz'
  with np.load(path,allow_pickle=False) as z:
   ratio=np.asarray(z['ratio'],float); anchor=np.asarray(z['anchor_valid'],float); pred=ratio*anchor
   rat_meta.append({'path':str(path),'selected_epochs':int(z['selected_epochs']),'minimum_epochs':int(z['minimum_epochs']), 'train_ratio_wmape':float(z['train_wmape']), 'outer_ratio_wmape':float(z['outer_ratio_wmape'])})
  rats.append(pred)
 parent_pred=0.5*mdv2+0.5*np.mean(parent,axis=0)
 cand=0.5*mdv2+0.5*np.mean(parent+rg+rats,axis=0)
 ep=np.abs(y-parent_pred); ec=np.abs(y-cand)
 pw=float(ep.sum()/np.abs(y).sum()); cw=float(ec.sum()/np.abs(y).sum()); delta=50*(pw-cw)
 rows.append({'fold':fold,'candidate':'dual_ratio32_rg12_ensemble','score_delta_vs_base6':delta,'mae_delta_vs_base6':float(ec.mean()-ep.mean()),'parent_time_wmape':pw,'candidate_time_wmape':cw,'finite':bool(np.isfinite(cand).all()),'positive':bool((cand>0).all()),'count':int(len(y)),'components':{'base_seeds':list(BASE),'rg12_seeds':list(RG),'ratio32_seeds':list(RAT),'formula':'0.5*MDV2 + 0.5*mean(6 base experts + rg12 seeds 260957,260958 + ratio32 seeds 260959,260960)'},'extras':rg_meta+rat_meta})
 print(fold,'delta',delta,'parent',pw,'cand',cw,'finite',np.isfinite(cand).all(),'positive',(cand>0).all())
ds=[r['score_delta_vs_base6'] for r in rows]
summary={'dual_ratio32_rg12_ensemble':{'fold_deltas':ds,'mean':float(np.mean(ds)),'worst_fold':float(min(ds)),'all_fold_positive':bool(all(x>0 for x in ds)),'valid':bool(all(r['finite'] and r['positive'] for r in rows))}}
result={'round':26,'proposal':str(ROOT/'ROUND26_PROPOSAL.json'),'rows':rows,'summary':summary,'comparison_boundary':'LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2_6seed_ProductTime base6; no official score/test labels.','no_training':True,'no_test_labels_for_fitting':True,'no_zip':True,'no_official_score':True,'no_rl':True,'fixed_weights_before_scoring':True,'formula':'C=0.5*MDV2+0.5*mean(6 base experts + rg12 seeds260957,260958 + ratio32 seeds260959,260960)','comparison_to_round24':json.loads((ROOT/'round24_fresh_ratio32_portfolio.json').read_text())['summary'],'comparison_to_round25':json.loads((ROOT/'round25_fresh_ratio32_portfolio.json').read_text())['summary']}
(ROOT/'round26_dual_ratio_ensemble.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'round26_dual_ratio_ensemble.log').write_text('\n'.join([f'ROUND26 start formula={result["formula"]} comparison=LOCAL_BASE6_ONLY no_training=True',* [f'ROUND26 {r["fold"]} delta={r["score_delta_vs_base6"]:+.9f} parent_wmape={r["parent_time_wmape"]:.9f} candidate_wmape={r["candidate_time_wmape"]:.9f} finite={r["finite"]} positive={r["positive"]}' for r in rows],f'ROUND26 summary mean={summary["dual_ratio32_rg12_ensemble"]["mean"]:+.9f} worst={summary["dual_ratio32_rg12_ensemble"]["worst_fold"]:+.9f} all_positive={summary["dual_ratio32_rg12_ensemble"]["all_fold_positive"]}', 'ROUND26 done; no candidate ZIP created']),encoding='utf-8')
