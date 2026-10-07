"""Read-only r04 development diagnostics and realized-menu replay. No training."""
from pathlib import Path
import sys,json,hashlib,importlib.util
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
WORK=HERE.parent
sys.path.insert(0,str(WORK/'v20y_final_20260926'))
import core
SEEDS=(260927,260928)
FOLDS=('dev0','dev1','dev2')
HASHES={}
def read(p):
 p=Path(p);HASHES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text(encoding='utf-8'))
def arrays(p):
 p=Path(p);HASHES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 with np.load(p) as z:return {k:z[k].copy() for k in z.files}
def write(n,d): (HERE/n).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def corr(a,b):
 return float(np.corrcoef(a,b)[0,1]) if np.std(a)>1e-12 and np.std(b)>1e-12 else None
def stats(y,p,b):
 delta=p-b;gain=np.abs(y-b)-np.abs(y-p)
 return dict(n=len(y),reference_mae=float(np.abs(y-b).mean()),candidate_mae=float(np.abs(y-p).mean()),mean_mae_gain=float(gain.mean()),score_delta=float(50*gain.sum()/y.sum()),mean_signed_correction=float(delta.mean()),mean_absolute_correction=float(np.abs(delta).mean()),max_absolute_correction=float(np.abs(delta).max()),correction_residual_correlation=corr(delta,y-b),fraction_improved=float((gain>0).mean()),bias=float((p-y).mean()))

data=core.read_train(WORK/'v20y_final_20260926/data')
for p in (WORK/'v20y_final_20260926/data').glob('train_*.csv'):HASHES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
foldrows=[];curves=[];replaynodes=[];causalnodes=[];pool=[]
for fold in FOLDS:
 base=WORK/'structural_dream_20260927_r04/runs'/fold
 proto=read(base/'PROTOCOL.json');batch=read(base/'BATCH.json');tr=proto['fold']['train'];va=proto['fold']['valid'];y=data.iloc[va].tap_time_len.to_numpy(float)
 mdv=arrays(proto['fold']['path'])['pred'][:,1]
 store={};metadata={}
 for job in batch['jobs']:
  result=read(base/'jobs'/job['id']/'result.json');a=arrays(base/'jobs'/job['id']/'prediction.npz')
  assert result['prediction_sha256']==HASHES[str((base/'jobs'/job['id']/'prediction.npz').relative_to(ROOT))]
  assert a['train'].tolist()==tr and a['valid'].tolist()==va
  store[job['id']]=a;metadata[job['id']]=result
 champion=.5*mdv+.5*np.mean([store[f'champion_expert_{s}']['raw'][:,1] for s in SEEDS],axis=0)
 candidates={}
 for kind in ('product_frozen','product_augmented_frozen','product_joint','product_augmented_joint'):
  candidates[kind]=.5*mdv+.5*np.mean([store[f'F_{kind}_s{s}']['raw'][:,1] for s in SEEDS],axis=0)
 comp=WORK/'structural_dream_20260927_r04_complement/runs'/fold
 cb=read(comp/'BATCH.json')
 compvalues=[]
 for seed in SEEDS:
  key=f'G_complement_pairs_s{seed}';a=arrays(comp/'jobs'/key/'prediction.npz');result=read(comp/'jobs'/key/'result.json');assert a['valid'].tolist()==va and a['train'].tolist()==tr
  compvalues.append(a['raw'][:,1]);store[key]=a;metadata[key]=result
 candidates['complement_graph']=.5*mdv+.5*np.mean(compvalues,axis=0)
 warm={mode:.5*mdv+.5*np.mean([store[f'F_{mode}_frozen_s{s}']['main_eval_predictions'][:,1] for s in SEEDS],axis=0) for mode in ('product','product_augmented')}
 components={}
 for mode in warm:
  a=candidates[mode+'_frozen']-warm[mode]
  components[mode]=dict(attention_only_vs_warmup=stats(y,candidates[mode+'_frozen'],warm[mode]),correlation_with_main_augmentation=corr(a,warm['product_augmented']-warm['product']))
 bins={}
 features=batch['jobs'][-1]['recipe']['input_features']+['tap_time_len']
 for f in features:
  trainval=data.iloc[tr][f].to_numpy(float);evalval=data.iloc[va][f].to_numpy(float)
  if f=='spout_no': masks=[(str(v),evalval==v)for v in sorted(set(trainval))];edges=None
  else:
   edges=np.quantile(trainval,[.25,.5,.75]);bi=np.digitize(evalval,edges);masks=[(f'Q{i+1}',bi==i)for i in range(4)]
  bins[f]=dict(train_derived_edges=None if edges is None else edges.tolist(),buckets={name:{k:stats(y[mask],v[mask],champion[mask])for k,v in candidates.items()}for name,mask in masks if mask.sum()})
 foldrows.append(dict(fold=fold,n=len(y),models={k:stats(y,v,champion)for k,v in candidates.items()},components=components,feature_buckets=bins))
 pool.append((y,champion,candidates,warm))
 for key,result in metadata.items():
  if key.startswith('champion_'):continue
  job=result['proposal'];inner=result['learner']['inner'];cv=inner['curve'];active=result['active_target_diagnostics'];best=inner['best_epochs'];selected=next(v for v in cv if v['epoch']==best)
  curves.append(dict(fold=fold,id=key,seed=job['seed'],inner_selected_epoch=best,inner_executed_epochs=inner['epochs_executed'],inner_baseline_loss=cv[0]['inner_stop_normalized_mae'],inner_best_loss=inner['best_inner_stop_normalized_mae'],inner_last_loss=cv[-1]['inner_stop_normalized_mae'],inner_last_fit_loss=cv[-1].get('inner_fit_normalized_mae'),full_train_wmape=active['training_wmape'],outer_wmape=active['evaluation_wmape'],outer_minus_train_wmape=active['evaluation_wmape']-active['training_wmape']))
  deployed=.5*mdv+.5*store[key]['raw'][:,1]
  originalparent=job.get('parent_id')
  iscomp=key.startswith('G_');created=(cb if iscomp else batch)['frozen_at']
  node=dict(id=fold+'/'+key,phase=fold,seed=job['seed'],status='completed',recipe=job['recipe'],parent_id=None,mechanism_control_not_historical_parent=originalparent,created_at=created,started_at=result['started_at'],completed_at=result['completed_at'],seconds=result['seconds'],mean_generalization_gap=100*(active['evaluation_wmape']-active['training_wmape']),outcome=dict(delta_score=stats(y,deployed,champion)['score_delta']))
  replaynodes.append(node)
  cnode=dict(node,parent_id=None if originalparent is None else fold+'/'+originalparent);causalnodes.append(cnode)
y=np.concatenate([v[0]for v in pool]);champion=np.concatenate([v[1]for v in pool]);cp={k:np.concatenate([v[2][k]for v in pool])for k in pool[0][2]};wp={k:np.concatenate([v[3][k]for v in pool])for k in pool[0][3]}
pooled={k:stats(y,v,champion)for k,v in cp.items()}
components={mode:dict(attention_only_vs_warmup=stats(y,cp[mode+'_frozen'],wp[mode]),correlation_with_main_augmentation=corr(cp[mode+'_frozen']-wp[mode],wp['product_augmented']-wp['product']))for mode in wp}
# Compare only realized fixed-menu nodes. Existing schema rejects simultaneous
# factorial controls as causal parents; preserve that diagnostic separately.
spec=importlib.util.spec_from_file_location('historical_replay',WORK/'overnight_dream_20260927/policy_replay.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
groups,excluded=r.classify_records(causalnodes)
write('LINEAGE_AUDIT.json',dict(literal_parent_exclusions=excluded,kept_literal_nodes=sum(map(len,groups.values())),all_realized_nodes=len(replaynodes),explanation='Factorial controls are same-batch hypotheses, not children proposed after parent feedback. Flat-menu replay stores controls separately; it does not invent temporal ancestry.'))
replays={str(b):r.replay_history(replaynodes,b) for b in (30,60,120)}
write('REPLAY_RECORDS.json',replaynodes);write('REPLAY.json',replays)
write('DIAGNOSTICS.json',dict(scope='development dev0/dev1/dev2 only; no confirmation or competition test inputs',reference='Current ProductAugmented fixed half-MDV2, two seeds',rows=len(y),pooled=pooled,components=components,folds=foldrows,curves=curves,limitations=['Same reused development labels; subgroup findings are posthoc hypotheses, not fresh validation.','Per-seed comparisons use a two-seed champion and are not mechanism-matched ablations; contrasts between equal-seed controls are separately described.','Warmup main snapshots are pre-joint-training; joint prediction minus warmup is NOT an isolated attention contribution.','Historical replay uses observed menus and scores only; no unseen architecture performance is simulated.']))
for source in (Path(__file__), WORK/'v20y_final_20260926/core.py', WORK/'overnight_dream_20260927/policy_replay.py'):
 HASHES[str(source.relative_to(ROOT))]=hashlib.sha256(source.read_bytes()).hexdigest()
write('INPUT_HASHES.json',HASHES)
print(json.dumps(dict(pooled=pooled,components=components,curves=curves,literal_parent_excluded=len(excluded)),indent=2))
