"""Update the live research record from reviewed real execution, never add reward."""
from pathlib import Path
import json,datetime,hashlib
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
clock=datetime.datetime.now(datetime.timezone.utc).isoformat()
review=read(R/'reviews/CROSS_MOMENT_ROOT_ENGINEERING_RESULT_REVIEW.json')
snapshot=read(R/'runtime/OPEN_FRONTIERS_SNAPSHOT.json');row=snapshot['actual_engineering']['cross_moment']
assert review['complete_internal_pair'] and review['actual_fit_calls']==4 and not review['outer_scored']
assert row['status']=='ROOT_REVIEWED_COMPLETE_AFTER_ONE_ZERO_FIT_COLD_RECOVERY'
latest=dict(status=row['status'],time=clock,frozen_directory='model_dream/frozen_cross_moment_fccea6af28bc',
 source_sha256='84408fc55507bd4c8339adc58641b0bb47cf84bbe9550365437b6af254e872a9',
 helper_sha256='fccea6af28bc22d9be772814e6cc8d4f16c74ddde73a0b9aa454177bc93bfc22',
 root_review='reviews/CROSS_MOMENT_ROOT_ENGINEERING_RESULT_REVIEW.json',root_review_sha256=sha(R/'reviews/CROSS_MOMENT_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 actual_fit_calls=4,actual_passes=70,optimizer_updates=650,all_eight_same_and_fresh_cold_exact=True,
 zero_fit_cold_recovery_calls=1,initial_concurrent_cold_contention_preserved=True,
 selected_inner_mae_min={a:x['selected_inner_mae_min'] for a,x in review['arms'].items()},
 selected_treatment_minus_control_mae_min=review['selected_active_minus_masked_mae_min'],
 actual_scientific_scope='Single reused dev0 internal selection and own-refit; no outer target score or official gain',
 disposition=review['disposition'],new_candidate_established=False,new_official_gain=False,verified_launcher_alive=False)
proposals=[dict(agent='model_parallel_second',path='model_dream/after_cross_moment_complete_feedback',status='AUTONOMOUS_SOURCE_RESEARCH_ASSIGNED_NOT_GATE_APPROVED',
 actual_fit_calls=0,root_prescribes_mechanism=False,feedback='Full cross-moment curves, probes and cold receipts; no seed/clock sweep'),
 dict(agent='independent_model_parallel_frontier',path='model_dream/parallel_independent_frontier_20261003',status='INDEPENDENT_SOURCE_RESEARCH_ASSIGNED_NOT_GATE_APPROVED',
 actual_fit_calls=0,root_prescribes_mechanism=False,feedback='Historical failures and parent-world descriptive limits; check actual graph coverage')]
for name in ('CURRENT_STATE.json','RESEARCH_PLAN.json'):
 v=read(R/name);v['latest_update_utc']=clock
 if v.get('current_autonomous_research',{}).get('source_sha256')=='89733d92cf2ebcac9ff478f0209376c7e464e21d66e296aa32c63ecd45dfafc4':
  v['previous_latent_aggregation_complete']=v['current_autonomous_research']
 v['current_autonomous_research']=latest
 v['next_model_selected_research']=dict(status='TWO_INDEPENDENT_SOURCE_TASKS_ASSIGNED_NO_NEW_TRAINING_GATE',proposals=proposals)
 v['submission_decision'].update(status='HOLD_FOR_USEFUL_IMPROVEMENT_OR_QUALIFIED_INFORMATION_VALUE',user_reported_remaining_today=3,
  one_opportunity_reserved_for_other_codex=True,reason='User permits waiting; tiny reused-inner branch difference does not justify a ticket')
 v['cpu_utilization_followup']=dict(status='INDEPENDENT_WHOLE_MACHINE_AND_QUEUE_AUDIT_IN_PROGRESS',total_cpu_cap=20,logical=22,
  current_training_jobs_running=0,source_tasks_assigned=2,measured_pair_concurrent=True,
  actual_pair_compute_finished_under_one_minute=True,measured_free_gib=snapshot['available_gib'],
  measured_all_machine_used_cores=snapshot['all_machine_used_cores'],memory_reserve_gib=5,
  finding='Short finite pair completed; insufficient ready independent gated work creates idle gap. Two parallel source tasks assigned.',
  no_claim_of_continuous_90percent_cpu=True,no_failed_recipe_repeats=True,foreign_processes_untouched=True)
 if name=='CURRENT_STATE.json':v['actual_jobs_running_at_update']=0
 put(R/name,v)
put(R/'runtime/ACTUAL_FAMILY_STATUS_OVERLAY.json',dict(time=clock,original_formal_dispatch_preserved=True,formal_count=32,
 actual_latest=latest,source_tasks=proposals,policy_reward_emitted=False,
 scope='Current actual family status; old frozen formal MODEL_DISPATCH is a historical contract, not this pair status'))
marker='20261003_CROSS_MOMENT_COMPLETE_AND_PARALLEL_SOURCE_PREPARATION'
paragraph=f'''\n{marker} ({clock})\nNew cross-moment full pair actually completed: 4 fits/70 epochs/650 updates, two arm processes concurrent. Both select epoch5; masked/active inner Time MAE4.9755866251/4.9755282057 min. Eight real same/fresh cold states passed; active initially deferred on live cold lock and one0-fit resume completed, original source/failure/launcher report preserved. Gate moves but selected extra-branch fit-X output gap only about1.4e-7min; no useful demonstrated breakthrough, no outer score/official benefit/candidate. Fixed recipe STOP, no seed/lr/clock/radius sweep.\nRoot plus independent read current main/run/science/contracts before one freeze; reviewed_source84408fc... runtimefccea6af... in frozen_cross_moment_fccea6af28bc. Cross case now in monitor; do not mistake old formal32/old MODEL_DISPATCH for live actual state.\nUser CPU concern is real: finite pair finishes in~40sec and ready queue is short; model_parallel_second and independent_model_parallel_frontier separately assigned open autonomous source work, mechanisms not preselected by root, no actual-fit authorization yet. Resource scheduling audit pending. Native1/worker, dynamic20/22core cap, pre5.9/runtime5GiB; never fill CPU by duplicate failed recipes, no otherAI changes.\nToday3 submission opportunities user reported, anotherCodex1 reserved; HOLD until meaningful improvement or qualified information-value experiment. IC01 remains scoreunknown/manual only.\n'''
for name in ('SUPERVISOR.txt','HISTORY_DEFECTS_AND_RESEARCH_RESET.txt'):
 p=R/name
 if marker not in p.read_text(encoding='utf-8'):
  with p.open('a',encoding='utf-8') as f:f.write(paragraph)
(R/'CURRENT_REPORT.txt').write_text('Latest real family: cross-moment pair complete4fits70epochs650updates;8same/fresh coldPASS; one0-fit lock-contention recovery. Tiny single reused-inner delta, no candidate/official gain. Two independent autonomous source tasks assigned; no new traininggate yet. CPU queue audit pending. Today3 user tickets,1 reserved otherCodex; HOLD.\n',encoding='utf-8')
print(json.dumps(dict(status=latest['status'],source_tasks_assigned=2,actual_running=0,submission='HOLD',official_gain=False)))
