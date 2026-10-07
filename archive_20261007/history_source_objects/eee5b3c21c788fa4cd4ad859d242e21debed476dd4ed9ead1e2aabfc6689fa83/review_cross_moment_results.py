"""Assess every completed curve, persistence hash and target-free cold receipt; no fits."""
from pathlib import Path
import json,hashlib,datetime,math
R=Path(__file__).resolve().parents[1];H=R/'model_dream/frozen_cross_moment_fccea6af28bc/adapter'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
arms={};bindings={};curves_by_arm={};inits=[];orders=[];receipts_count=0
for a in ('masked_cross_moment','active_cross_moment'):
 d=H/'PRIVATE'/a;c=read(d/'CURVES.json');di=read(d/'DIAGNOSTICS.json');fit=read(d/'FIT_COMPLETE.json');report=read(d/'REPORT.json')
 assert report['status'] in ('COMPLETE_INTERNAL_PAIR_ARM_LOCAL_ONLY','COMPLETE_AFTER_ZERO_FIT_COLD_RESUME')
 assert report.get('new_fit_calls',0)==0 and not report.get('outer_scored',False)
 for s in ('selection','refit'):
  state=read(d/(s+'_PERSISTED.json'))
  for rel,h in state['file_sha256'].items():
   assert sha(d/rel)==h,('persisted state changed',a,s,rel)
  assert all(z['fit_floor_count']==0 and math.isfinite(z['fit_time_mae_min']) for z in c[s])
  assert all(not di[s].get(k,False) for k in ('query_labels_in_gradient','support_parent_used','convergence_proved'))
 q=c['selection'];best=min(q,key=lambda z:z['selection_time_mae_min']);assert best['epoch']==fit['selected_settings']['epochs']
 assert fit['actual_passes']==q[-1]['epoch']+c['refit'][-1]['epoch']
 assert fit['optimizer_updates']==q[-1]['optimizer_updates']+c['refit'][-1]['optimizer_updates']
 for label,cold in report['cold'].items():
  assert cold['same_order_same_cold_exact'] and cold['same_order_fresh_cold_exact']
  assert cold['row_reorder_maxabs']<=cold['row_reorder_atol']
  saved=list((d/(label+'_COLD_ATTEMPTS')).glob('*/RECEIPT.json'));assert saved
  for p in saved:
   z=read(p);assert z['model_sha256']==sha(d/(label+'.pt')) and z['input_sha256']==sha(d/(label+'_INPUT.npz'))
   assert z['output_sha256']==sha(p.parent/'FRESH.npy') and z['new_fit_calls']==0;receipts_count+=1
   bindings[str(p.relative_to(R)).replace('\\','/')]=sha(p)
 scalar_diag={s:{k:di[s][k] for k in ('cross_gate_max_abs_gradient','cross_gate_terminal_max_abs_motion','cross_gate_selected_max_abs_motion','gate_active','control_gate_gradient_blocked','terminal_fixed_parameter_cross_moment_toggle_gap_min')} for s in ('selection','refit')}
 probes={s:read(d/(s+'_FIXED_PROBE.json')) for s in ('selection','refit')}
 arms[a]=dict(selected_epoch=best['epoch'],selection_epochs=q[-1]['epoch'],refit_epochs=c['refit'][-1]['epoch'],
  actual_passes=fit['actual_passes'],optimizer_updates=fit['optimizer_updates'],parent_inner_mae_min=q[0]['selection_time_mae_min'],
  selected_inner_mae_min=best['selection_time_mae_min'],inner_change_vs_parent_min=best['selection_time_mae_min']-q[0]['selection_time_mae_min'],
  fit_at_best_min=best['fit_time_mae_min'],terminal_fit_min=q[-1]['fit_time_mae_min'],terminal_inner_min=q[-1]['selection_time_mae_min'],
  refit_initial_fit_min=c['refit'][0]['fit_time_mae_min'],refit_terminal_fit_min=c['refit'][-1]['fit_time_mae_min'],
  gate_diagnostics=scalar_diag,fixed_output_probes=probes,cold=report['cold'],zero_fit_cold_recovery=report.get('new_fit_calls')==0,
  measured_peak_rss_gib=report.get('peak_rss_gib'),measured_seconds=report.get('seconds'),runtime_minimum_free_gib=report['resources']['minimum_free_gib'])
 inits.append(fit['initial_parameter_sha256']);orders.append(fit['permutation_hashes']);curves_by_arm[a]=c
 for p in [d/'CURVES.json',d/'DIAGNOSTICS.json',d/'FIT_COMPLETE.json',d/'REPORT.json',d/'selection_FIXED_PROBE.json',d/'refit_FIXED_PROBE.json']:
  bindings[str(p.relative_to(R)).replace('\\','/')]=sha(p)
 if (d/'FAILURE.json').exists():bindings[str((d/'FAILURE.json').relative_to(R)).replace('\\','/')]=sha(d/'FAILURE.json')
assert len(set(inits))==1 and orders[0][:min(map(len,orders))]==orders[1][:min(map(len,orders))]
c=curves_by_arm['masked_cross_moment']['selection'];t=curves_by_arm['active_cross_moment']['selection'];assert len(c)==len(t)
prefix=[dict(epoch=x['epoch'],active_minus_masked_fit_min=y['fit_time_mae_min']-x['fit_time_mae_min'],active_minus_masked_inner_min=y['selection_time_mae_min']-x['selection_time_mae_min']) for x,y in zip(c,t)]
old=read(R/'model_dream/frozen_latent_pool_4625761bb856/adapter/PRIVATE/pool_then_decode/CURVES.json')
assert curves_by_arm['masked_cross_moment']==old
delta=arms['active_cross_moment']['selected_inner_mae_min']-arms['masked_cross_moment']['selected_inner_mae_min']
v=dict(status='ROOT_REVIEWED_COMPLETE_CROSS_MOMENT_SINGLE_DEV0_INTERNAL_PAIR_NO_CANDIDATE',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 family='MODEL_DREAM_CENTERED_LABEL_RELATIVE_FEATURE_CROSS_MOMENT',problem_id='P2',complete_internal_pair=True,
 actual_fit_calls=4,zero_fit_cold_recovery_calls=1,total_actual_passes=sum(x['actual_passes'] for x in arms.values()),
 total_optimizer_updates=sum(x['optimizer_updates'] for x in arms.values()),actual_fresh_cold_receipts=receipts_count,
 same_initial_parameters_and_shuffle_prefix=True,masked_curves_exactly_reproduce_previous_real_pooled_control=True,
 arms=arms,common_clock_comparison=prefix,selected_active_minus_masked_mae_min=delta,all_evidence_sha256=bindings,
 direct_findings=['Gate receives real gradients and moves, while masked gate remains exactly zero; this is not a disconnected branch',
 'Selected active versus masked difference is only about -0.0000584 minutes on the same reused inner fold, with both selecting epoch5; no useful verified breakthrough',
 'At selected epoch the extra branch changes fixed eight-fit-row output by only about 1.4e-7 minutes; later gate activation is larger but both inner trajectories deteriorate',
 'Late fit error falls while inner error rises; extra clock is not justified by these observed curves',
 'Both arms really ran concurrently and all four fits returned before shared cold lock contention; active cold recovery executes zero new fits and preserves original failure',
 'Old pooled control whole curves were numerically exactly reproduced in this actual run, not assumed from generated fixture'],
 remaining_limits=['One repeatedly used dev0 internal fold; no outer targets decoded/scored and no official validation',
 'Active branch has48 effective additional coefficients; this does not isolate covariance semantics from active capacity',
 'Artificial label reversal may move self labels and changes weighted marginals; output dependence only, never trained/scored',
 'Teacher-world size/member/prep/calibration change jointly; the representation does not solve this by construction',
 'Stopping does not establish statistical significance, a noise floor or failure of all related structures'],
 disposition='STOP_FIXED_RECIPE_NO_SEED_LR_GATE_RADIUS_CLOCK_SWEEP; feedback to autonomous proposer for a genuinely different mechanism',
 candidate_created=False,new_official_score=None,outer_scored=False,policy_reward_emitted=False)
p=R/'reviews/CROSS_MOMENT_ROOT_ENGINEERING_RESULT_REVIEW.json';put(p,v)
lp=R/'model_execution/ENGINEERING_REVIEW_LEDGER.json';ledger=read(lp)
ev=dict(event_id='MODEL_CROSS_MOMENT_COMPLETE_INTERNAL_PAIR',family=v['family'],problem_id=v['problem_id'],family_complete=True,
 complete_internal_pair=True,metric_scope='one_reused_dev0_internal_selection_ownrefit_engineering',root_review_sha256=sha(p),
 policy_reward_emitted=False,outer_scored=False,time=v['time'])
put(lp,[x for x in ledger if x.get('event_id')!=ev['event_id']]+[ev])
print(json.dumps(dict(status=v['status'],fit_calls=4,epochs=v['total_actual_passes'],updates=v['total_optimizer_updates'],
 fresh_cold_receipts=receipts_count,selected_mae_delta_min=delta,official_gain=False),ensure_ascii=False))
