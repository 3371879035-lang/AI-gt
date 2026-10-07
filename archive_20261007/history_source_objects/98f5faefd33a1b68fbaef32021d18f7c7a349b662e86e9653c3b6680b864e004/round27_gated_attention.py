from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import importlib.util, json, hashlib, numpy as np
from threadpoolctl import threadpool_limits
SRC=Path(r'D:\AI+钢铁\work\repro\overnight.py'); ROOT=Path(r'D:\AI+钢铁\research\overnight_20260929'); CACHE=ROOT/'pool'; LOG=ROOT/'round27_gated_attention_stdout.log'; OUT=ROOT/'round27_gated_attention.json';
ns={'__name__':'round27_gated_attention'}; exec(compile(SRC.read_text(encoding='utf-8').split('T0 = time.time()')[0],str(SRC),'exec'),ns)
mod=ROOT/'distribution_gated_attention.py'; spec=importlib.util.spec_from_file_location('distribution_gated_attention',mod); D=importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
FOLDS=('dev0','dev1','dev2'); SEEDS=(260961,260962); BASE_SEEDS=(260927,260928,260931,260932,260933,260934); TAG='gatedattn12';
def say(s): print(s,flush=True); LOG.open('a',encoding='utf-8').write(s+'\n')
def cfg():
 r=json.loads(json.dumps(ns['BASE'])); r.update({'target_scope':'time','mode':'median_mae','width':12,'depth':2,'epochs':300,'min_epochs':80,'patience':40,'eval_every':5,'learning_rate':0.001,'weight_decay':0.003,'batch_size':256,'backbone':'additive','pair_names':json.loads(json.dumps(ns['P0'])),'interaction_kind':'gated_attention'}); return r
def path(seed,fold): return CACHE/f'round27_gatedattn12__{seed}__{fold}.npz'
def fit(job):
 seed,fold=job; p=path(seed,fold)
 if p.exists():
  with np.load(p,allow_pickle=False) as z:
   if 'time' in z.files and np.isfinite(z['time']).all() and (z['time']>0).all() and int(z['selected_epochs'])>=int(z['minimum_epochs']): return job,True,'cached'
 tr,va=ns['FOLDS'][fold]
 try:
  with threadpool_limits(limits=1): pred,meta=D.fit_predict(cfg(),ns['X'][tr],ns['Y'][tr],ns['X'][va],seed=seed,feature_names=ns['NAMES'])
  t=np.asarray(pred[:,1],float); sel=int(meta.get('selected_epochs',-1)); minimum=int(meta.get('minimum_inner_training_epochs',cfg()['min_epochs']))
  if sel<minimum or sel<=0 or not np.isfinite(t).all() or (t<=0).any(): raise ValueError(f'illegal output selected={sel} minimum={minimum}')
  train=np.asarray(meta['train_predictions'],float)[:,1]; ytr=np.asarray(ns['Y'][tr,1],float); yva=np.asarray(ns['Y'][va,1],float)
  trw=float(np.abs(ytr-train).sum()/np.abs(ytr).sum()); ovw=float(np.abs(yva-t).sum()/np.abs(yva).sum())
  inner=meta.get('inner',{}); np.savez_compressed(p,time=t,selected_epochs=np.asarray(sel),minimum_epochs=np.asarray(minimum),actual_epochs=np.asarray(int(meta.get('actual_epochs',-1))),train_wmape=np.asarray(trw),outer_wmape=np.asarray(ovw),meta_json=np.asarray(json.dumps({'inner_curve':inner.get('curve',[]),'trainable_parameters':meta.get('trainable_parameters'),'backbone_parameters':meta.get('backbone_parameters'),'runtime_seconds':meta.get('runtime_seconds'),'fitted_state_sha256':meta.get('fitted_state_sha256')},ensure_ascii=False),dtype='U'))
  return job,True,{'selected_epochs':sel,'minimum_epochs':minimum,'train_wmape':trw,'outer_wmape':ovw,'params':meta.get('trainable_parameters')}
 except Exception as e: return job,False,f'{type(e).__name__}: {str(e)[:300]}'
def evaluate():
 rows=[]
 for seed in SEEDS:
  for fold in FOLDS:
   with np.load(path(seed,fold),allow_pickle=False) as z: ex=np.asarray(z['time'],float); sel=int(z['selected_epochs']); minimum=int(z['minimum_epochs']); trw=float(z['train_wmape']); ovw=float(z['outer_wmape']); meta=json.loads(str(z['meta_json'].item()))
   y=np.asarray(ns['Y'][ns['FOLDS'][fold][1],1],float); md=np.asarray(ns['MDV2'][fold],float); parents=[np.asarray(ns['cached_time']('base',s,fold),float) for s in BASE_SEEDS]
   pp=.5*md+.5*np.mean(parents,axis=0); cc=.5*md+.5*np.mean(parents+[ex],axis=0); pw=float(np.abs(y-pp).sum()/np.abs(y).sum()); cw=float(np.abs(y-cc).sum()/np.abs(y).sum()); rows.append({'fold':fold,'seed':seed,'candidate':f'base6_plus_{TAG}','score_delta_vs_base6':50*(pw-cw),'mae_delta_vs_base6':float(np.abs(y-cc).mean()-np.abs(y-pp).mean()),'parent_time_wmape':pw,'candidate_time_wmape':cw,'expert_time_wmape':float(np.abs(y-ex).sum()/np.abs(y).sum()),'selected_epochs':sel,'minimum_epochs':minimum,'train_wmape':trw,'outer_wmape':ovw,'train_outer_gap':ovw-trw,'trainable_parameters':meta.get('trainable_parameters'),'finite':bool(np.isfinite(cc).all()),'positive':bool((cc>0).all()),'count':len(y)})
 summary={}
 for seed in SEEDS:
  rr=[r for r in rows if r['seed']==seed]; ds=[r['score_delta_vs_base6'] for r in rr]; summary[str(seed)]={'fold_deltas':ds,'mean':float(np.mean(ds)),'worst_fold':float(min(ds)),'all_fold_positive':bool(all(x>0 for x in ds)),'valid':bool(all(r['finite'] and r['positive'] for r in rr)),'selected_epochs':[r['selected_epochs'] for r in rr],'train_outer_gaps':[r['train_outer_gap'] for r in rr]}
 return rows,summary
say(f'ROUND27B start gated_attention width12 pair_names={ns["P0"]} seeds={SEEDS} comparison=LOCAL_BASE6_ONLY')
jobs=[(s,f) for s in SEEDS for f in FOLDS]; ok=bad=0
with ThreadPoolExecutor(max_workers=min(len(jobs),int(ns['WORKERS']))) as ex:
 for job,good,detail in ex.map(fit,jobs):
  say(f'ROUND27B fit {job} good={good} detail={detail}'); ok+=good; bad+=not good
if bad: raise RuntimeError(f'fit failures={bad}')
rows,summary=evaluate()
for r in rows: say(f'ROUND27B {r["seed"]} {r["fold"]} delta={r["score_delta_vs_base6"]:+.9f} train={r["train_wmape"]:.9f} outer={r["outer_wmape"]:.9f} gap={r["train_outer_gap"]:.9f} epochs={r["selected_epochs"]}')
res={'round':'27B','proposal':str(ROOT/'ROUND27B_GATED_ATTENTION_PROPOSAL.json'),'architecture':'low-cap conditional gated attention with zero-initialized bounded tanh residual over product pair channels; dynamic two-token gate from full input; width=12 depth=2','seeds':list(SEEDS),'rows':rows,'summary':summary,'module_sha256':hashlib.sha256(mod.read_bytes()).hexdigest(),'comparison_boundary':'LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2_6seed_ProductTime base6; no official score/test labels.','no_test_labels_for_fitting':True,'no_rl':True,'no_zip':True,'no_official_score':True}
OUT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); say('ROUND27B done; no candidate ZIP created')
