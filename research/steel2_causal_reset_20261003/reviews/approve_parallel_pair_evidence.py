"""Publish reviewed frozen source and selected aggregate counts only."""
from pathlib import Path
import json,hashlib,sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));import publication
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
selected=['reviews/freeze_physical_companion.py','reviews/launch_physical_companion.py','reviews/review_physical_companion_results.py','reviews/freeze_parent_interval.py','reviews/launch_parent_interval.py','reviews/review_parent_interval_results.py','reviews/update_parallel_pair_state.py','reviews/approve_parallel_pair_evidence.py','reviews/approve_companion_resource_profile.py','reviews/approve_companion_resource_profile_v2.py','reviews/approve_companion_resource_profile_v3.py','reviews/PHYSICAL_COMPANION_INDEPENDENT_SOURCE_REVIEW.json','reviews/PARENT_INTERVAL_INDEPENDENT_SOURCE_REVIEW.json','reviews/PHYSICAL_COMPANION_ROOT_FREEZE_REVIEW.json','reviews/PARENT_INTERVAL_ROOT_FREEZE_REVIEW.json','reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE.json','reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE_V2.json','reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE_V3.json']
for key in ('PHYSICAL_COMPANION','PARENT_INTERVAL'):
 p=R/'reviews'/(key+'_ROOT_ENGINEERING_RESULT_REVIEW.json');v=read(p)
 c={k:v[k] for k in ('status','time','family','problem_id','actual_fit_calls','total_actual_passes','total_optimizer_updates','actual_fresh_cold_receipts','complete_internal_pair','disposition','outer_scored','candidate_created','policy_reward_emitted')}
 c['full_local_root_review_sha256']=sha(p)
 c['arms']={a:{k:x[k] for k in ('selected_epoch','selection_epochs','refit_epochs','actual_passes','optimizer_updates','parent_inner_mae_min','selected_inner_mae_min','change_vs_parent_min')} for a,x in v['arms'].items()}
 c['common_clock_comparison']=v['common_clock_comparison']
 c['scope']='Aggregate epoch measurements; no row-level labels, predictions, coefficients, model packs or explicit row indices.'
 q=R/'reviews'/(key+'_PUBLIC_COMPACT.json');put(q,c);selected.append(str(q.relative_to(R)).replace('\\','/'))
B='model_dream/frozen_physical_companion_76c9c22153a6/'
selected += [B+n for n in ('source.py','PROTOCOL.json','test_generated_contracts.py','GENERATED_CONTRACTS.json','adapter/main.py','adapter/run.py','adapter/resource_guard.py','adapter/cold_attempts.py','adapter/execution_mutex.py','adapter/ROOT_GATE.json','adapter/GENERATED_REPORT.json','adapter/ENGINEERING_SOURCE_REPORT.json','adapter/test_execution_mutex_real.py','adapter/EXECUTION_MUTEX_REAL_REPORT.json')]
A='model_dream/frozen_parent_interval_cd1ee4848593/'
selected += [A+n for n in ('main.py','PROPOSAL.json','test_generated.py','test_tensor_contracts.py','GENERATED_TEST_REPORT.json','SYNTHETIC_REPORT.json','SOURCE_REVIEW.json','actual_engineering/run.py','actual_engineering/resource_guard.py','actual_engineering/cold_attempts.py','actual_engineering/execution_mutex.py','actual_engineering/ROOT_GATE.json','actual_engineering/GENERATED_REPLAY_REPORT.json','actual_engineering/test_generated_replay.py')]
p=R/'PUBLICATION_APPROVED_SOURCE_FILES.json';by={x['path']:x for x in read(p)}
for rel in selected:
 f=R/rel
 if not f.is_file() or len(f.read_bytes())>350000:raise RuntimeError('Missing or notconcise rootreviewed source '+rel)
 if f.suffix=='.json':publication.check_json(read(f))
 by[rel]=dict(path=rel,sha256=sha(f))
put(p,list(by.values()));print(json.dumps(dict(new_reviewed_paths=len(selected),total_approved=len(by),private_rows_coefficients_models_added=False)))
