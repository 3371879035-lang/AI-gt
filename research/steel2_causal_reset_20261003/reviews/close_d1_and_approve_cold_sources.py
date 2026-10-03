"""Record personally read completed D1 and gates for two model-authored cold sources."""
from pathlib import Path
import json, sys, hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now,snapshot
from dream_runtime.parallel_next.runtime_gate import external_pending

audit_path=ROOT/'reviews/D1_stopped_readonly/REVIEW.json'
audit=read(audit_path)
assert sha(audit_path)=='fbb7b51a92e6d50e84317daeb680a9f0f424fc48fd2e88df9636f6652fe00a7a'
assert not audit['confirmed_blockers'] and all(audit['checks'].values())
bindings=[]
for b in audit['report_bindings']:
    p=ROOT/'model_execution/actual_d1'/b['arm']/'ACTUAL_REPORT.json'
    assert sha(p)==b['sha256']
    r=read(p)
    assert r['selected_settings']['selectedcandidate_kind']=='zero'
    assert r['selected_settings']['selectedaccepted_steps']==0
    assert r['outer_scored'] is False and r['outer_targets_decoded'] is False
    assert r['protocol_sha256']=='f005e7dda55f4dd95df731885fc1473d1c10186510627883d6dde4da9c44e7c0'
    for name,h in r['source_files'].items():
        assert sha(Path(r['process']['source_path'])/name)==h
    bindings.append(dict(arm=b['arm'],path=p.relative_to(ROOT).as_posix(),sha256=b['sha256']))
stopped=read(ROOT/'model_execution/actual_d1/stopped_head_body/ACTUAL_REPORT.json')
exact=[]; smooth=[]
for row in stopped['selection_curves']:
    if 'certificate' in row:exact.append(row['certificate'])
    exact.extend(row.get('exact_certificates',[]));smooth.extend(row.get('smooth_adjoint_certificates',[]))
assert len(exact)==9 and len(smooth)==8
for c in exact:
    assert c['converged']
    for metric,tol in [('primal_l2','primal_tolerance'),('dual_l2','dual_tolerance'),('stationarity_beta_l2','stationarity_beta_tolerance'),('stationarity_z_linf','stationarity_z_tolerance')]:assert c[metric]<=c[tol]
assert all(c['converged'] and c['min_hessian_eigenvalue']>0 and c['stationarity_linf']<1e-8 and c['adjoint_residual_linf']<1e-8 for c in smooth)
opps=[c for c in stopped['selection_curves'] if 'opportunity' in c]
assert len(opps)==4 and all(c['accepted'] and c['exact_risk_after']<c['exact_risk_before'] and c['serving_trust_max']<.02 for c in opps)
review=dict(status='ROOT_REVIEWED_COMPLETE_LAST_ENGINEERING_ARM',time=now(),arm='stopped_head_body',
    actual_report_sha256=sha(ROOT/'model_execution/actual_d1/stopped_head_body/ACTUAL_REPORT.json'),
    source_files=stopped['source_files'],protocol_sha256=stopped['protocol_sha256'],
    root_read_actual_source_selection_refit_certificates_cold_and_independent_review=True,
    independent_readonly_sha256=sha(audit_path),selection_candidates=audit['selection_candidates'],
    real_accepted_body_updates=4,exact_certificates=9,smooth_certificates=8,all_certificates_pass=True,
    zero_refit_skips_body_head=True,cold_selected_and_fixture_bitwise=True,
    fixture_is_synthetic_not_selected_learned_state=True,elapsed_seconds=stopped['seconds'],resources=stopped['resources'],
    outer_scored=False,candidate=False,policy_reward_emitted=False,
    conclusion='Four accepted physical cross-risk improvements; inner body remains worse than zero. Selected own refit is zero.')
put(ROOT/'reviews/D1_stopped_head_body_ROOT_REVIEW.json',review)
family=dict(status='ROOT_D1_COMPLETE_ENGINEERING_FAMILY_REVIEWED',time=now(),
    family='MODEL_DREAM_D1_EXCLUDED_BILEVEL_BODY',complete_family=True,actual_report_bindings=bindings,
    root_review_paths=['reviews/D1_frozen_body_ROOT_REVIEW.json','reviews/D1_full_implicit_body_ROOT_REVIEW.json','reviews/D1_stopped_head_body_ROOT_REVIEW.json'],
    all_arms_selected_zero=True,body_accepted_updates=dict(full_implicit_body=2,stopped_head_body=4),
    inner_time_MAE_min=audit['comparisons'],units=dict(Time='min',Iron='t'),
    fixed_recipe='STOP_internal_negative_no_rank_lambda_seed_lr_step_rescue',
    evidence_scope='Complete dev0 internal-selection engineering family; no outer evaluation or policy numeric reward.',
    real_learning_not_inert=True,generalization_gain_established=False,official_gain_established=False,
    candidate=False,outer_scored=False,policy_reward_emitted=False,
    limitation='Starting teachers A-only; adapted BODY sees both C blocks. Not fully honest OOF or independent validation.')
put(ROOT/'reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json',family)
assert external_pending(ROOT)==[]
ledger_path=ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json';ledger=read(ledger_path,[])
event_id='D1_COMPLETE_ENGINEERING_3ARM_V1'
if not any(x.get('event_id')==event_id for x in ledger):
    ledger.append(dict(event_id=event_id,family=family['family'],family_complete=True,metric_scope='internal_selection_only',
        root_review_sha256=sha(ROOT/'reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json'),
        policy_reward_emitted=False,outer_scored=False,time=now()))
    put(ledger_path,ledger)

source_specs=[('after_p6_feedback','CONTRACTIVE_DEPTH_SOURCE_ROOT_REVIEW.json','contractive_depth.py','32fa7d2b5acbd716c62b2ac18f69dd32de4a486f3b283ad8eb28edb315392462',10),
              ('after_p7_feedback','MEDIAN_MEMORY_SOURCE_ROOT_REVIEW.json','median_memory.py','07be99cee9aaf7306c01ad3688b5c877f1b6258bb5f12354d2731957b9925d4e',21)]
extras=['reviews/close_d1_and_approve_cold_sources.py','reviews/D1_stopped_readonly/REVIEW.json','reviews/D1_stopped_head_body_ROOT_REVIEW.json','reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json']
for folder,gate_name,main,h,checks in source_specs:
    source=ROOT/'model_dream'/folder;assert sha(source/main)==h
    manifest=read(source/'SOURCE_MANIFEST.json');files=manifest.get('files',manifest)
    for name,digest in files.items():
        assert (source/name).is_file() and sha(source/name)==digest
    if folder=='after_p7_feedback':
        for b in read(source/'HISTORY_BINDINGS.json')['bindings']:assert sha(b['path'])==b['sha256']
        assert all(read(source/'SYNTHETIC_REPORT.json')['checks'].values())
    else:assert read(source/'SYNTHETIC_REPORT.json')['contract_groups']==10
    texts={n:sha(source/n) for n in files if Path(n).suffix in ('.py','.md','.json')}
    gate=dict(status='ROOT_SOURCE_APPROVED_HELPER_REVIEW_REQUIRED_BEFORE_ACTUAL_FIT',time=now(),source_files=texts,
        root_read_full_main_proposal_model_decision_synthetic_contracts_manifest_and_history=True,
        bounded_history_not_global_novelty_proof=True,synthetic_contracts=checks,cold_full_Time=True,parent_Time_unused=True,
        formal_training_authorized=False,actual_training_authorized=False,
        next_scope='Write one paired dev0 original-worker selection to own-refit helper. Root reads helper before real execution.',
        outer_labels_not_decoded_or_scored=True,native_threads_per_worker=1,preimport_available_gib=5.9,runtime_reserve_gib=5,
        benefit_established=False,all_development_reused=True)
    put(ROOT/'reviews'/gate_name,gate)
    extras.append('reviews/'+gate_name)
    # Markdown decisions remain local because explicit publication accepts py/txt/json.
    extras.extend('model_dream/'+folder+'/'+n for n in files if Path(n).suffix in ('.py','.json'))

live=snapshot();state=read(ROOT/'CURRENT_STATE.json')
state.update(time=now(),status='ACTIVE_COLD_MODEL_SOURCE_ENGINEERING',actual_controller_alive=False,actual_counts=live['model_selected_actual']['counts'])
state['D1'].update(family_feedback_pending=False,complete_family_review='reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json',fixed_recipe_stopped=True)
state['next_open_source'].update(status='two_cold_sources_root_reviewed_actual_helpers_in_preparation',actual_training_started=False)
put(ROOT/'CURRENT_STATE.json',state)
plan=read(ROOT/'RESEARCH_PLAN.json');plan['current_model_selected_actual'].update(complete_family_feedback_pending=False,complete_family_review='reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json')
plan.update(latest_update_utc=now(),runtime_policy='Model v2 selects only reviewed fresh complete families. D1 engineering barrier released after exact three-arm binding; no fabricated outer reward.')
put(ROOT/'RESEARCH_PLAN.json',plan)
with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:
    f.write('\n最新覆盖：D1三actual臂已全部结束，controller自然退出。root读最后stopped全曲线/9exact和8smooth证书/冷加载及独立只读0阻断；四accepted真实risk下降但inner仍劣zero，所有三臂选zero。完整family gate见reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json，固定recipe STOP；不扫rank/lambda/seed/step，不因加速重跑失败。仅internal engineering反馈，无outer评分或policy数值reward。之前stopped仍在训的文字属于已过时状态。\n两个模型自主冷启动完整Time源已root亲读并绑定：after_p6_feedback为16步contractive tied latent map vs1步同图；after_p7_feedback为排自身fit-label memory的implicit logistic-CDF median vsmean同图。均parentTime不用，只保留parentIron。源gate通过但尚未实际fit，原worker paired selection→ownrefit helper仍待root亲读/明确预算/合法label边界后执行，不把sourcePASS叫训练。\n')
report=ROOT/'CURRENT_REPORT.txt';text=report.read_text('utf-8')
text=text.replace('当前原D1 stopped臂仍独立运行，fullimplicit已完成且所有inner候选不如zero，完整family需等最后一臂；不重复启动。','D1三臂已全部完成、完整审阅：fullimplicit2步、stopped4步真实接受，仍全部inner输zero并选zero；固定配方停止，无outer评分或新候选。')
report.write_text(text,encoding='utf-8')
approved={i['path']:i for i in read(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',[])}
for name in extras:approved[name]=dict(path=name,sha256=sha(ROOT/name))
put(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',list(approved.values()))
print(json.dumps(dict(status='D1_complete_and_two_cold_sources_reviewed',external_pending=external_pending(ROOT),counts=live['counts'],approvedfiles=len(approved))))
