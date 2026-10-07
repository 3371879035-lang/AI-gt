"""Read complete own completed traces remotely; download only scalar diagnostics.

No extra GPU context, training, model loading or labels. Full trace bytes are
verified against the original completed RESULT receipt before summarization.
"""
import hashlib,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent));from remote import SSH_OPTIONS,HOST
RROOT='/home/ubuntu/ai_gt_gpu_20261003/study_energy_v2'
items=[]
for path in sorted((ROOT/'results').glob('*/RESULT.json')):
 r=json.loads(path.read_text())
 assert re.fullmatch(r'repeat_f[012]_inner_(transformer_mae|picnn_gap|picnn_implicit_mae)__to\d{5}',r['id'])
 items.append(dict(id=r['id'],result_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   trace_sha256=r['trace_sha256']))
script=f'''import pathlib,json,hashlib,statistics,os
os.nice(10)
root=pathlib.Path({RROOT!r});rows=[]
for item in {items!r}:
 p=root/'results'/item['id'];rb=(p/'RESULT.json').read_bytes()
 assert hashlib.sha256(rb).hexdigest()==item['result_sha256']
 r=json.loads(rb);tb=(p/'STAGES.json').read_bytes()
 assert hashlib.sha256(tb).hexdigest()==r['trace_sha256']==item['trace_sha256']
 t=json.loads(tb);assert len(t)==r['completed_steps']==r['trace_rows']
 assert all(row['step']==i+1 and row['arm']==r['arm'] and row['query_truth_absent'] is True for i,row in enumerate(t))
 assert all(row['all_gradients_finite'] is True for row in t)
 norms=[row['preclip_gradient_norm'] for row in t]
 batch_physical=[row['diagnostics']['physical_mae'] for row in t]
 solver={{}}
 for key in ['stationarity','adjoint_residual','minimum_target_hessian','maximum_solver_iterations']:
  values=[row['diagnostics'][key] for row in t if key in row['diagnostics']]
  if values:solver[key]={{'minimum':min(values),'maximum':max(values),'mean':statistics.mean(values)}}
 rows.append(dict(id=r['id'],scope=r['scope'],arm=r['arm'],completed_steps=r['completed_steps'],
  original_RESULT_sha256=item['result_sha256'],trace_sha256=item['trace_sha256'],
  complete_actual_trace_scanned=True,training_trajectory_rebuilt=False,
  first_update=t[0],last_update=t[-1],
  gradient_norm=dict(minimum=min(norms),maximum=max(norms),mean=statistics.mean(norms),
   first64_mean=statistics.mean(norms[:64]),last64_mean=statistics.mean(norms[-64:]),
   fraction_above_clip10=sum(v>10 for v in norms)/len(norms)),
  sampled_FIT_physical_MAE=dict(first64_mean=statistics.mean(batch_physical[:64]),
   last64_mean=statistics.mean(batch_physical[-64:]),not_a_whole_FIT_or_query_metric=True),
  solver_diagnostics=solver,all_gradients_finite=True,
  recorded_parameter_hash_changed=r['initial_parameter_sha256']!=r['parameter_sha256'],
  optimizer_or_RNG_state_independently_audited=False,query_truth_absent=True))
print(json.dumps(dict(completed_trace_summaries=rows,other_processes_inspected=False,GPU_context_started=False)))
'''
response=subprocess.run(['ssh',*SSH_OPTIONS,HOST,'/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -'],
 input=script.encode('utf-8'),capture_output=True,check=True,timeout=60)
summary=json.loads(response.stdout)
fingerprint=hashlib.sha256(response.stdout).hexdigest()
out=ROOT/'reviews'/'completed_diagnostics';out.mkdir(parents=True,exist_ok=True)
path=out/(fingerprint+'.json')
if not path.exists():path.write_bytes(response.stdout)
print(json.dumps(dict(path=str(path),sha256=fingerprint,
 completed_segments=len(summary['completed_trace_summaries']),GPU_context_started=False,
 complete_actual_traces_scanned_not_retrained=True)))
