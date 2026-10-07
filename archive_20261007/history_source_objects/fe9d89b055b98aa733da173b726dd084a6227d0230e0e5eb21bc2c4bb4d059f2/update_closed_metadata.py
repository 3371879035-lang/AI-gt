"""Update only task mutable supervision, preserving byteexact previous versions."""
import datetime
import json
import os
from pathlib import Path
import uuid
from check_closed_feature_phase import check,BASE,file_sha,require

TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
OUT=BASE/'production_v1/decision_review_6000_v1'

def main():
    observation=check();now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    backup=OUT/('closure_metadata_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex)
    backup.mkdir(exist_ok=False)
    root=json.loads(Path(observation['authority']).read_text('utf8'))
    diag=TASK/'spout1_pool141_no_alignment_v1/ROOT_DIAGNOSTIC_ADMISSION.json'
    require(file_sha(diag)=='bc2ee1e3471b98fed667427f0d25223167313b35c2812ec95163dc4e2cf56d8e','Diagnostic admission changed')
    followup=BASE.parent/'followup_model_proposal_v1/MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json'
    require(file_sha(followup)=='3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699','Followup proposal changed')
    inputs={};outputs={}
    for name in ('CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt'):
        p=TASK/name;raw=p.read_bytes();(backup/name).write_bytes(raw);inputs[name]=file_sha(p)
    shared=dict(active_phase='feature_contrastive_v1',active_phase_status='stopped_fixed_recipe_native_closed_root_primary_reviewed',
        status_authority=observation['authority'],status_authority_sha256=observation['authority_sha256'],
        status_authority_sha256_scope='Actual zero-update consumption of independent model STOP; all12 primary reviewed; extended root scientific closure separate',
        frozen_runtime_state_authority=root['after']['path'],frozen_runtime_state_sha256=root['after']['sha256'],
        source_freeze_authority=str(BASE/'production_v1/scientific_freeze_v1/FREEZE.json'),
        source_freeze_authority_sha256='676684084b421be144cbab91e3daa8e637bf794f26e86ca850dcc8e360c17eab',
        real_source_and_recipe_freeze=str(BASE/'production_v1/scientific_freeze_v1/FREEZE.json'),
        real_source_and_recipe_freeze_sha256='676684084b421be144cbab91e3daa8e637bf794f26e86ca850dcc8e360c17eab',
        real_own_controller_identity=root['driver_identity'],real_own_controller_identity_authority=str(Path(root['after']['path']).parent.parent/('DRIVER_'+str(root['driver_identity']['pid'])+'.json')),
        active_phase_own_controller_identity=root['driver_identity'],active_phase_own_controller_identity_authority=str(Path(root['after']['path']).parent.parent/('DRIVER_'+str(root['driver_identity']['pid'])+'.json')),
        active_phase_controller_local_identity_status=observation['driver_identity_status'],
        current_worker_count=0,current_queued_count=0,current_worker_count_authority=observation['authority'],
        active_phase_scheduler_held_slots=0,active_phase_managed_children_at_snapshot=0,active_phase_worker_count_at_snapshot=0,active_phase_actual_audit_process_count_at_snapshot=0,active_phase_queued_count_at_snapshot=0,
        GPU_research_training_currently_active=False,GPU_port_is_implemented_and_training=False,
        active_phase_completed_research_updates_at_snapshot=108000,active_phase_actual_research_AdamW_updates=108000,
        active_phase_actual_research_backward_calls=108000,actual_closed_total_research_updates=108000,
        fixed_total_research_updates=108000,frozen_maximum_update_budget=276000,effective_admitted_research_updates=108000,
        frozen_maximum_update_budget_alias_scope='Historical prospective all12head20k+6SSL6k ceiling; primary gate failed so admitted and actual108k only.',
        fixed_minimum_nine_chain_updates=None,current_protocol_has_adaptive_fixed_segments=False,
        active_phase_audited_SSL_updates=36000,active_phase_audited_head_updates=72000,active_phase_audited_backward_calls=108000,
        active_phase_audited_segments=18,active_phase_saved_audit_completed_count_at_snapshot=60,
        active_phase_ongoing_updates_unknown=False,active_phase_current_optimizer_updates=0,
        active_phase_completed_research_updates_alias_scope='Closed scientific SSL36000+head72000; all108000 actual steps/backwards audited. Current updates0.',
        active_phase_model_continuation_decisions=1,active_phase_model_stop_decision=root['decision'],active_phase_native_closed=True,
        active_phase_root_primary_review=str(BASE/'ROOT_PRIMARY_6000_TERMINAL_REVIEW.json'),
        active_phase_root_primary_review_sha256='0e238c0a73b9b98c394c9f6fbf2e5c9bdf251bc58a8cc74ef13c872a2a5613f4',
        active_phase_root_scientific_review_closed=False,active_phase_root_scientific_review_pending=True,
        active_phase_all60_independent_review=str(OUT/'ALL60_EXTENDED_CURVE_REVIEW.json'),
        active_phase_all60_independent_review_sha256='e7f43a27cf4e3b87779f6e7b77a7bbc38075cfdb4fda75bef634ef25f1ecc8a2',
        active_phase_check_script=str(OUT/'check_closed_feature_phase.py'),active_phase_check_script_sha256=file_sha(OUT/'check_closed_feature_phase.py'),
        active_phase_check_default_is_local_readonly=True,active_phase_check_remote_argument=None,active_phase_check_update_argument=None,
        active_phase_quality_gain_claimed=False,promotion=False,new_official_gain=False,new_official_gain_or_submission_zip=False,
        new_official_gain_or_submission_zip_alias_scope='False for officialgain; diagnostic_zip_ready separately reports export readiness only.',
        diagnostic_zip_ready=True,latest_diagnostic_candidate_admission=str(diag),latest_diagnostic_candidate_admission_sha256=file_sha(diag),
        latest_diagnostic_candidate_zip_sha256='1e2f6de020fb3dd448c437adb5f6151c1121ce25eba204ca5b305b41a06f6344',
        latest_diagnostic_candidate_status='ready_not_uploaded',latest_diagnostic_candidate_official_score=None,
        latest_diagnostic_candidate_scientific_promotion=False,
        latest_diagnostic_candidate_classification='historical_tuned_bank_cachelevel_diagnostic_exception_not_pure_structural_model',
        diagnostic_submission_in_flight=False,automatic_competition_upload=False,
        next_independent_proposal=str(followup),next_independent_proposal_sha256=file_sha(followup),
        next_pipeline_name='scarf_terminal_supervised_functional_adaptation_v1',
        next_phase_status='independent_proposal_review_then_new_source_engineering_no_training',
        next_pipeline_status='proposal_only_not_implemented_not_admitted_not_trained',
        next_pipeline_engineering_in_progress=False,next_pipeline_CUDA_engineering_passed=False,
        next_pipeline_GPU_training_active=False,next_pipeline_GPU_research_training_active=False,
        next_pipeline_policy_live_adoption=False,next_pipeline_research_launch_claimed=False,next_pipeline_actual_research_updates=0,
        metadata_updated_at_utc=now,closed_metadata_evidence_backup=str(backup),
        remote_project='/home/ubuntu/ai_gt_gpu_20261003/feature_contrastive_v1_research_v1',max_gpu_workers=8,cpu_threads_each_gpu_worker=2,
        resource_cap_is_frozen_limit_not_current_worker_count=True)
    for name in ('CURRENT_STATE.json','SETTINGS.json'):
        p=TASK/name;old=json.loads(p.read_text('utf8'));history={k:old.get(k) for k in shared if k in old and old[k]!=shared[k]}
        old['historical_pre_STOP151_primary_aliases']={'backup_path':str(backup/name),'before_sha256':inputs[name],'values':history}
        old.update(shared)
        for k in ('controller_pid','native_controller_pid','active_controller_pid'):
            if k in old:old[k]=root['driver_identity']['pid']
        tmp=TASK/(name+'.closure151.tmp');tmp.write_text(json.dumps(old,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        os.replace(tmp,p);outputs[name]=file_sha(p)
    prior=(TASK/'SUPERVISOR.txt').read_text('utf8')
    current=(f'CURRENT CLOSED SCIENTIFIC PHASE ({now}): feature_contrastive_v1\n'
        'Status: stopped_fixed_recipe; independent model STOP actually consumed once; native closed=true.\n'
        f'Authority: {observation["authority"]}\nSHA256: {observation["authority_sha256"]}\n'
        f'Closed snapshot151: {root["after"]["path"]}\nSHA256: {root["after"]["sha256"]}\n'
        'Actual108000 optimizer/backward updates =SSL36000+head72000;18 segments;60 fresh saved audits. Zero additional updates/audits/workers/queue during STOP.\n'
        'Old initial driver23972 completed normally. Closing driver48872 is recorded only for the zero-update decision consumption. Neither is restarted.\n'
        'Frozen cap8/thread2 is a limit; no current training or current GPU utilization claim. Old102k modelDream,2000SAM and fullFITdiagnostic2000 remain separate histories.\n'
        'Root reviewed all12 primary points. Independent full60 curve review is complete; final root allcurve closure pointer will be added separately. Gate fails only this fixed protocol; no wholeSSL/convergence/significance claim.\n'
        f'Read-only shortcheck: {OUT/"check_closed_feature_phase.py"}\n'
        'Next independently selected proposal: terminalSSL supervised adaptation with fixedFIT activation tether; existing-direction deepening. Newsource/CPU/CUDA/admission/freeze not complete, NOT RUNNING.\n'
        f'Diagnostic candidate admission: {diag}\nSHA256: {file_sha(diag)}\n'
        'Diagnostic ZIP SHA256:1e2f6de020fb3dd448c437adb5f6151c1121ce25eba204ca5b305b41a06f6344 ready_not_uploaded; officialscore=null; promotion=false. Historicaltunedbank cacheleveldiagnostic exception, not purestructuralmodel or fullsaved-model reproduction.\n'
        'Daily5 and stagehighestofficial rules remain; Oct3 used0 is human report, not liveaccount verification. No automatic competition upload.\n')
    tmp=TASK/'SUPERVISOR.closure151.tmp';tmp.write_text(current+'\n----- PRESERVED PRIOR SUPERVISION -----\n'+prior,encoding='utf8');os.replace(tmp,TASK/'SUPERVISOR.txt');outputs['SUPERVISOR.txt']=file_sha(TASK/'SUPERVISOR.txt')
    receipt=dict(schema='feature_STOP151_mutable_metadata_update_v1',at_UTC=now,authority=observation,
        preserved_inputs=inputs,updated_outputs=outputs,backup=str(backup),freeze_source_gate_snapshot147_mutated=False,
        new_training=0,new_audit=0,new_query_truth_reads=0,SSH_calls=0)
    (backup/'RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(receipt_path=str(backup/'RECEIPT.json'),receipt_sha256=file_sha(backup/'RECEIPT.json'),outputs=outputs),ensure_ascii=False))

if __name__=='__main__':main()
