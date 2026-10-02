"""All artifacts and cached FIT conditioning; nine declared full trajectories."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import sys,pickle,time,traceback
import numpy as np
from common import ROOT,read,write,sha,metric
p=ROOT/'encoder_meta_origin_v37'
sys.path.insert(0,str(p/'snapshot'))
from router import create
from encoder_base import state_hash

def audit():
 if (p/'AUDIT_COMPLETED.json').exists():raise RuntimeError('No repeated completed audit')
 assert (p/'REPORT.json').exists() and read(p/'PRE_METRIC_GATE.json')['passed']
 s=read(p/'SESSION.json');plan=read(p/'AUDIT_PLAN.json');t=time.monotonic();es=[];ss=[]
 for n,h in s['sources'].items():assert sha(p/'snapshot'/n)==h
 rs=[read(z) for z in sorted((p/'results').glob('*/RESULT.json'))]
 assert len(rs)==len(list((p/'jobs').glob('*.json')))
 for r in rs:
  out=p/'results'/r['id'];j=read(p/'jobs'/(r['id']+'.json'))
  assert r['sources']==s['sources'] and r['data_sha256']==sha(j['data']) and r['config']==j['config']
  for n,k in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
   assert sha(out/n)==r[k]
  d=dict(np.load(j['data'],allow_pickle=False));pred=dict(np.load(out/'prediction.npz',allow_pickle=False))
  assert not set(d['fit_ids'])&set(d['query_ids']) and np.array_equal(d['query_ids'],pred['query_ids'])
  m=pickle.loads((out/'model.pkl').read_bytes());assert np.array_equal(m.predict(d['query_x']),pred['prediction'])
  if r['stage']=='outer':
   assert set(d)=={'fit_x','fit_y','fit_ids','query_x','query_ids'}
   mp=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
   assert sha(mp)==s['metrics_only_sha256'][r['fold']]
   truth=dict(np.load(mp,allow_pickle=False));assert np.array_equal(truth['ids'],pred['query_ids'])
   mm=metric(truth['y'],pred['prediction'])
  else:
   mm=metric(d['selection_y'],pred['prediction']);assert mm==r['metrics']
  rebuilt=False;cs=read(out/'CURVES.json')
  if r['config']['method']=='encoder_meta':
   assert sha(out/'STAGES.json')==r['stage_events_sha256'];ev=read(out/'STAGES.json')
   assert np.array_equal(m.fit_ids,d['fit_ids']) and np.array_equal(m.query_ids,d['query_ids'])
   assert m.steps==r['steps']
   z=next(v for v in cs if v['step']==m.steps)
   assert state_hash(m.net.state_dict())==z['initialization_sha256']
   assert state_hash(m.cached_params)==z['conditioned_encoder_sha256']
   before=state_hash(m.net.state_dict());cache=state_hash(m.cached_params);coef=m.coefficients.numpy().copy()
   m.refresh(d['fit_x'],d['fit_y'])
   assert before==state_hash(m.net.state_dict()) and cache==state_hash(m.cached_params)
   assert np.array_equal(coef,m.coefficients.numpy()) and np.array_equal(m.predict(d['query_x']),pred['prediction'])
   if r['config']['origin']=='direct':
    q=d['query_x'].copy();q[:,22:]=np.nan;assert np.array_equal(m.predict(q),pred['prediction'])
   elif r['config']['origin']=='time':assert np.array_equal(pred['prediction'][:,0],d['query_x'][:,22])
   if r['stage']=='inner' and r['config']['id'] in plan['preregistered_full_inner_reconstructions']:
    fresh=create(j['config']);fresh.bind_ids(d['fit_ids'],d['query_ids'])
    h=fresh.fit(d['fit_x'],d['fit_y'],selection=(d['query_x'],d['selection_y']),fixed=j['fixed_steps'],seed=j['seed'])
    assert h['curves']==cs and h['stage_events']==ev and h['steps']==r['steps']
    assert state_hash(fresh.net.state_dict())==state_hash(m.net.state_dict())
    assert state_hash(fresh.cached_params)==state_hash(m.cached_params)
    assert np.array_equal(fresh.predict(d['query_x']),pred['prediction'])
    rebuilt=True
   ss.append(dict(job=r['id'],stage=r['stage'],fold=r['fold'],selected=r['steps'],curves=cs,
    source_meta_gradient_sum=sum(v['meta_gradient_norm'] for v in ev),
    support_gradient_sum=sum(v['support_gradient_norm'] for v in ev),
    actual_support_exposures=sum(v['support_rows'] for v in ev),
    actual_metaquery_exposures=sum(v['metaquery_rows'] for v in ev),
    complete_trajectory_rebuilt=rebuilt,cached_conditioning_recomputed_exact=True))
  es.append(dict(id=r['id'],source_data_model_prediction_hashes_valid=True,saved_inference_exact=True,
   full_trajectory_rebuilt=rebuilt,recomputed_metrics=mm,result_sha256=sha(out/'RESULT.json')))
  print(dict(audited=r['id'],full_trajectory_rebuilt=rebuilt),flush=True)
 assert sum(v['full_trajectory_rebuilt'] for v in es)==9
 o=read(p/'OUTER_REVIEW.json')
 for r in o['rows']:assert next(v for v in es if v['id']==r['job_id'])['recomputed_metrics']==r['metrics']
 write(p/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_curves=ss,all_saved_artifacts_audited=True,
  representative_full_trajectory_count=9,all_trajectories_rebuilt=False))
 write(p/'FEEDBACK_REVIEW.json',dict(status='artifact_audit_complete_pending_root_interpretation',
  all_checks_passed=True,completed_unique_jobs=len(rs),evidence=es,representative_full_trajectory_count=9,
  all_trajectories_rebuilt=False,winner_aggregates=o['aggregates'],scientific_promotion=False))
 write(p/'reviewed_jobs.json',dict(reviewed=[dict(id=v['id'],result_sha256=v['result_sha256'],
  artifact_review=True,full_trajectory_rebuilt=v['full_trajectory_rebuilt']) for v in es]))
 write(p/'AUDIT_COMPLETED.json',dict(complete=True,seconds=time.monotonic()-t,all_trajectories_rebuilt=False,
  representative_full_trajectory_count=9,all_cached_conditioning_recomputed=True))

if __name__=='__main__':
 try:audit()
 except Exception:
  write(p/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc()));raise
