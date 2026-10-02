"""Review actual completed committee artifacts; never invent pending outcomes."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
import numpy as np
from sklearn.model_selection import KFold
from controller import save
from review_expert_complete import read
from aligned_crossfit_committee import AlignedCommittee,digest_array
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrays_sha(*arrays):
 h=hashlib.sha256()
 for a in arrays:
  a=np.ascontiguousarray(a);h.update(str((a.dtype.str,a.shape)).encode('ascii'));h.update(a.tobytes())
 return h.hexdigest()
def state_sha(state):
 h=hashlib.sha256()
 for k,v in state.items():h.update(k.encode('utf8'));h.update(v.detach().numpy().tobytes())
 return h.hexdigest()
def main():
 if (ROOT/'REVIEW_45.json').exists():raise FileExistsError('Immutable completed review exists')
 eid='E397_AlignedDisjointTeacherCommittee'
 if not all((ROOT/'results'/(eid+'__'+f+'.json')).exists() for f in ('dev0','dev1')):
  print(json.dumps(dict(status='pending actual results; no scores inferred')));return
 with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as ds:X=ds['X'].astype(float);Y=ds['y'].astype(float);names=ds['names'].tolist()
 rows=[];jobs=[]
 for f in ('dev0','dev1'):
  v,c,a,row=read(eid,f)
  if sha(v['model_path'])!=v['model_sha256']:raise ValueError('Model changed')
  m=AlignedCommittee.load(v['model_path'])
  np.testing.assert_array_equal(m.predict(X[a['valid_idx']],a['parent']),a['pred'])
  for pred,metrics in [(a['pred'],v['metrics']),(m.predict_control(X[a['valid_idx']],a['parent']),v['same_source_controls']['global_disagreement_route']['metrics'])]:
   np.testing.assert_array_equal(pred[:,0],a['parent'][:,0])
   w=abs(pred-a['truth']).sum(0)/abs(a['truth']).sum(0)
   np.testing.assert_allclose(w,[metrics['wmape_iron'],metrics['wmape_time']],rtol=0,atol=1e-14)
  stages=[]
  manifest=json.loads((ROOT/'data/warm_experts'/f/'manifest.json').read_text('utf8'))
  with np.load(ROOT/'data/parents_w07'/f/'predictions.npz') as p:
   for stage,key in [('selection','selection_train_idx'),('refit','train_idx')]:
    ids=p[key].astype(int);trace=c[stage][0]['teacher_rebuilds'];splits=list(KFold(3,shuffle=True,random_state=v['seed']).split(ids))
    if len(trace)!=39:raise ValueError('Teacher count')
    checkpoints=[]
    import torch
    for e in manifest[stage]['entries']:
     if sha(e['checkpoint_path'])!=e['checkpoint_sha256'] or sha(e['source_path'])!=e['source_sha256']:raise ValueError('Original recipe/source changed')
     checkpoints.append(torch.load(e['checkpoint_path'],map_location='cpu',weights_only=True))
    for t in trace:
     fit,meta=splits[t['component']];cp=checkpoints[t['member']]
     if t['teacher_fit_global_sha256']!=digest_array(ids[fit]) or t['meta_fit_global_sha256']!=digest_array(ids[meta]) or not t['meta_labels_not_passed_to_teacher']:raise ValueError('Scope mismatch')
     recipe=cp['recipe'];cols=[names.index(n) for n in recipe['input_features']] if recipe['input_features'] is not None else list(range(22))
     if arrays_sha(X[ids[fit]][:,cols],Y[ids[fit]])!=t['teacher_training_arrays_sha256']:raise ValueError('Actual teacher training array mismatch')
     if t['source_sha256']!=manifest[stage]['entries'][t['member']]['source_sha256'] or t['recipe_sha256']!=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest():raise ValueError('Source/recipe mismatch')
     if t['selected_epochs']!=t['own_inner_selected_epochs']:raise ValueError('Teacher selected epoch mismatch')
     if stage=='refit':
      actual_meta,teacher=m.groups[t['component']]
      np.testing.assert_array_equal(actual_meta,meta)
      if state_sha(teacher.checkpoints[t['member']]['state_dict'])!=t['saved_state_sha256']:raise ValueError('Serving teacher state differs from trained teacher')
    stages.append(dict(stage=stage,actual_teachers=39,membership_and_training_arrays_recomputed=True,
     saved_refit_state_hash_verified=stage=='refit',selected_epoch_range=[min(t['selected_epochs'] for t in trace),max(t['selected_epochs'] for t in trace)],
     first={k:z for k,z in c[stage][0].items() if k!='teacher_rebuilds'},last=c[stage][-1]))
  row.update(stages=stages,model_sha256=v['model_sha256'],all_targets_exact_parent=bool(np.array_equal(a['pred'],a['parent'])),
   context_epoch=v['selected_settings']['epochs'],global_control_epoch=v['selected_settings']['global_control_epochs'],
   global_control_score_delta=v['same_source_controls']['global_disagreement_route']['metrics']['score']-v['parent_metrics']['score'],
   actual_exact_teacher_serving_states_checked=True)
  rows.append(row);jobs.append(v['job_id'])
 deltas=[r['delta'] for r in rows]
 save(ROOT/'REVIEW_45.json',dict(time=datetime.now(timezone.utc).isoformat(),batch=45,status='COMPLETE 2/2',observed=rows,
  interpretation='Read actual fit/inner/outer traces: same serving teacher states and complement-only arrays checked. Reused folds are exploratory, not untouched confirmation. Positive scores alone do not authorize a robustness claim or official forecast. If identity/no improvement, retire unchanged aligned gate recipe; alignment, meta-fit partition and averaging changed jointly, so no pure-shift causal claim.',
  both_reused_folds_positive=all(d>0 for d in deltas),LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,not_full_Dream_RSI_RRSI=True))
 ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'));save(ROOT/'reviewed_jobs.json',sorted(set(ledger+jobs)))
 print(json.dumps(dict(reviewed=2,ledger=len(set(ledger+jobs)),deltas=deltas,context_epochs=[r['context_epoch'] for r in rows])))
if __name__=='__main__':main()
