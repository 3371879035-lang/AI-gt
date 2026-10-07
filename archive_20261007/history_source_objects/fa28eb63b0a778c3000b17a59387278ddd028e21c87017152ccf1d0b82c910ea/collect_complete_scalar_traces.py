"""Read both own complete trace states on CPU; no train/inference/audit/truth."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0,str(TASK));sys.path.insert(0,str(HERE.parent/'cold_sam_v1'))
from remote import run
import runtime_common as c

def main():
    if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
    if (HERE/'COMPLETE_SCALAR_TRACE_REVIEW.json').exists():raise FileExistsError('Preserve first full trace review')
    manifest=c.read(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json')
    records={method:points[-1] for method,points in manifest['fixed_readouts'].items()}
    script=f'''from pathlib import Path
import hashlib,json,math,sys
root=Path('/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1')
sys.path.insert(0,str(root/'capsule'));sys.path.insert(0,str(root/'capsule/source'))
import runtime_common as c
import source_engine as base
m,f,d=c.validate_freeze(root/'capsule',root/'RESEARCH_FREEZE.json')
out=root/'sam_recovery_monitored_v1/scalar_trace_review_v1'
out.mkdir(exist_ok=False)
c.write(out/'PID.json',dict(own_identity=c.own_identity(),source_hashes=m['source_hashes'],
 trace_read_only=True,model_constructed=False,optimizer_updates=0,backward_calls=0,
 inference_or_decoder_audit_performed=False,query_truth_read=False))
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
records={records!r};full={{}};reviews={{}};trace_hashes={{}}
for method,r in records.items():
 path=Path(r['checkpoint']);assert c.sha(path)==r['checkpoint_sha256']
 state=torch.load(path,map_location='cpu',weights_only=False)
 assert base.tree_hash(state)==r['complete_state_sha256']
 trace=state['trace'];assert len(trace)==1000 and state['steps']==1000
 assert [row['step'] for row in trace]==list(range(1,1001))
 assert all(row['method']==method for row in trace)
 raw=json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
 trace_hash=hashlib.sha256(raw).hexdigest();trace_hashes[method]=trace_hash
 full[method]=trace
 fields=['FIT_loss','FIT_neighbor_loss','first_raw_gradient_norm','preclip_gradient_norm','perturbation_norm']
 scalar={{}}
 for key in fields:
  values=[float(row[key]) for row in trace]
  assert all(math.isfinite(v) for v in values)
  scalar[key]=dict(first=values[0],last=values[-1],minimum=min(values),maximum=max(values),
    mean=sum(values)/len(values),zero_count=sum(v==0 for v in values),
    first100_mean=sum(values[:100])/100,last100_mean=sum(values[-100:])/100)
 clips=[row['step'] for row in trace if row['preclip_gradient_norm']>10]
 bad={{key:[row['step'] for row in trace if not row.get(key)] for key in
     ['all_gradients_finite','restore_before_optimizer_exact','query_truth_absent']}}
 count_bad=[row['step'] for row in trace if row['optimizer_updates_this_step']!=1
  or row['FIT_forward_backward_passes_this_step']!=2 or row['cumulative_gradient_passes']!=2*row['step']
  or row['active_parameter_tensors']!=35 or row['inactive_parameter_tensors']!=16
  or row['active_parameter_scalars']!=20450 or row['batch_rows']!=128]
 rho=0 if method=='rho0_doublepass' else .05
 radius_bad=[row['step'] for row in trace if not math.isclose(row['perturbation_norm'],rho,
  rel_tol=64*sys.float_info.epsilon,abs_tol=float.fromhex('0x0.0000000000001p-1022'))]
 larger=[row['step'] for row in trace if row['FIT_neighbor_loss']>row['FIT_loss']]
 smaller=[row['step'] for row in trace if row['FIT_neighbor_loss']<row['FIT_loss']]
 reviews[method]=dict(checkpoint_path=str(path),checkpoint_sha256=r['checkpoint_sha256'],
  complete_state_sha256=r['complete_state_sha256'],trace_sha256=trace_hash,trace_steps=1000,
  first_complete_row=trace[0],last_complete_row=trace[-1],scalar_summary=scalar,
  gradient_clip_threshold=10,gradient_clip_applied_steps=clips,gradient_clip_applied_count=len(clips),
  bool_invariant_failures=bad,step_budget_or_graph_invariant_failures=count_bad,
  perturbation_radius_invariant_failures=radius_bad,neighbor_loss_larger_count=len(larger),
  neighbor_loss_smaller_count=len(smaller),neighbor_loss_equal_count=1000-len(larger)-len(smaller),
  declared_every_gradient_finite=True,no_quality_or_query_metric_read=True,
  clip_count_is_not_failure=True,loss_values_are_sampled_FIT_objective_not_full_FIT_or_inner_score=True)
 assert all(not v for v in bad.values()) and not count_bad and not radius_bad
sample_equal=all(a['sampled_FIT_indices_sha256']==b['sampled_FIT_indices_sha256'] for a,b in
 zip(full['rho0_doublepass'],full['sam_rho005']))
assert sample_equal
scalar_path=out/'COMPLETE_SCALAR_TRACES.json';c.write(scalar_path,dict(schema='paired_complete_training_scalar_traces_v1',traces=full))
report=dict(schema='paired_complete_saved_scalar_trace_review_v1',read_at_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
 source_hashes=m['source_hashes'],capsule_manifest_sha256=c.sha(root/'capsule/CAPSULE.json'),original_freeze_sha256=d,
 scalar_trace_file=str(scalar_path),scalar_trace_file_sha256=c.sha(scalar_path),trace_content_hashes=trace_hashes,
 arms=reviews,all1000_sampled_FIT_index_hashes_paired_exact=sample_equal,total_actual_trace_update_records=2000,
 existing_AdamW_updates_described=2000,existing_backward_calls_described=4000,
 additional_AdamW_updates=0,additional_backward_calls=0,additional_inference_or_saved_audit=False,
 original_FIT_log_failure_cause_unknown=True,no_stationarity_or_generalization_proof_from_gradient_magnitude=True,
 query_truth_read=False,GPU_context_created=False,model_constructed=False)
c.write(out/'REVIEW.json',report)
print(json.dumps(dict(report=report,report_sha256=c.sha(out/'REVIEW.json'),complete_scalar_trace_artifact=dict(
 sha256=c.sha(scalar_path),path=str(scalar_path)))))
'''
    wrapper=json.loads(run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script,timeout=60).decode('utf-8'))
    c.write(HERE/'COMPLETE_SCALAR_TRACE_REVIEW.json',wrapper)
    report=wrapper['report']
    print(json.dumps(dict(report_sha256=wrapper['report_sha256'],full_scalar_trace_sha256=report['scalar_trace_file_sha256'],
        trace_rows=report['total_actual_trace_update_records'],all1000_FIT_batches_paired_exact=True,
        summaries={method:r['scalar_summary'] for method,r in report['arms'].items()},
        clip_counts={method:r['gradient_clip_applied_count'] for method,r in report['arms'].items()},
        additional_updates=0,query_truth_read=False),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
