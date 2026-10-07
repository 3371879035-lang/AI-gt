"""Activate only mutable supervision from pinned actual snapshot and observations."""
import datetime,hashlib,json,shutil,uuid
from pathlib import Path
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
TASK=BASE.parent.parent/'gpu_breakthrough_20261003'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p,h=None):
    if h:assert sha(p)==h
    return json.loads(Path(p).read_text('utf-8-sig'))
def ref(p):return {'path':str(p),'sha256':sha(p)}
obsfile=BASE/'stage_runtime_v1/FIRST_ACTUAL_RESEARCH_OBSERVATION.json'
o=read(obsfile,'52bf11e79c1bef09c8d99f1f850db80f71059024666ca3da4eaa9b5585747fbf')
children=o['actual_remote_observation']['own_recorded_children'];assert len(children)==8 and all(v['alive'] is True and v['identity_status']=='own_identity_exact' for v in children.values())
assert o['serial']==19 and o['audited_scientific_updates']==0 and o['attention'] is None and o['closed'] is False
assert o['controller_identity_status']=={'alive':True,'identity_status':'own_identity_exact'}
assert sum(v=='pending' for v in o['chain_statuses'].values())==4
snapshot=read(o['immutable_snapshot']['path'],o['immutable_snapshot']['sha256']);config=read(o['config']['path'],o['config']['sha256'])
contract=read(config['contract']['path'],config['contract']['sha256'])
release=BASE/'root_warm_admission_v1/scientific_live_admission_v2/ROOT_NATIVE_RELEASE_GATE.json'
rr=read(release,'f6b2e22e6182a771d242e1dc772982cdb6233d351d10928038e2e3ba0da8a088');assert rr['passed'] and rr['runtime_config']==o['config']
now=datetime.datetime.now(datetime.timezone.utc).isoformat();out=BASE/'stage_runtime_v1'/('actual_phase_metadata_'+uuid.uuid4().hex);out.mkdir()
closed=BASE.parent/'feature_contrastive_v1/ROOT_FULL_SAVED_CURVE_SCIENTIFIC_CLOSURE.json'
freeze=BASE/'root_warm_admission_v1/whole_source_freeze_v2/FREEZE.json';assert sha(freeze)==contract['study_binding']['freeze_sha256']
rootlive=BASE/'root_warm_admission_v1/scientific_live_admission_v2/ROOT_LIVE_ADMISSION.json'
rootobs=BASE/'root_warm_admission_v1/scientific_live_admission_v2/ROOT_INITIAL_LIVE_OBSERVATION.json'
check=BASE/'stage_runtime_v1/check_warm_phase.py';r=o['actual_remote_observation']['aggregate_resources']
updates={'metadata_updated_at_utc':now,'active_phase':'followup_model_proposal_v1','active_phase_name':'warm_adaptation_research_v1',
 'active_phase_status':'actual_native_supervised_adaptation_research_running','active_phase_running':True,
 'status_authority':str(obsfile),'status_authority_sha256':sha(obsfile),'real_own_controller_identity':o['controller_identity'],
 'real_own_controller_identity_authority':str(BASE/'root_warm_admission_v1/scientific_live_admission_v2/NATIVE_LAUNCH.json'),
 'real_source_and_recipe_freeze':str(freeze),'real_source_and_recipe_freeze_sha256':sha(freeze),
 'source_freeze':str(freeze),'source_freeze_sha256':sha(freeze),
 'real_gpu_snapshot':str(obsfile),'real_gpu_snapshot_sha256':sha(obsfile),'active_phase_runtime':o['runtime'],
 'active_phase_RUNTIME_CONFIG':o['config'],'active_phase_root_live_admission':ref(rootlive),
 'active_phase_native_release_gate':ref(release),'active_phase_immutable_state':dict(o['immutable_snapshot'],serial=o['serial']),
 'active_phase_snapshot_serial':19,'active_phase_snapshot_path':o['immutable_snapshot']['path'],
 'active_phase_snapshot_sha256':o['immutable_snapshot']['sha256'],'active_phase_attention':None,
 'active_phase_controller_closed':False,'active_phase_native_closed':False,'active_phase_completed':False,
 'active_phase_completed_audited_scientific_updates':0,'active_phase_completed_research_updates':0,
 'active_phase_completed_research_updates_at_snapshot':0,'active_phase_actual_completed_updates':0,
 'active_phase_actual_optimizer_updates':0,'active_phase_actual_backward_calls':0,
 'active_phase_actual_updates_alias_scope':'Completed and independently saved-audited new stage updates only; ongoing actual optimizer updates are unknown.',
 'active_phase_audited_savepoints':0,'active_phase_completed_saved_checkpoint_points':0,
 'active_phase_ongoing_updates_unknown':True,'active_phase_budget_updates':72000,'active_phase_initial_admitted_scientific_updates':72000,
 'active_phase_budget_alias_scope':'Prospective new warm stage12chains×6000; excludes inheritedSSL6000+head6000,coreCUDA42 and all closed histories.',
 'active_phase_worker_count':8,'current_worker_count':8,'current_queued_count':4,'active_phase_queued_count':4,
 'active_phase_audit_process_count':0,'current_worker_count_authority':str(obsfile),
 'active_phase_recorded_own_worker_identities':{v['chain_id']:v['recorded_identity'] for v in children.values()},
 'active_phase_unreviewed_saved_checkpoint_steps':{v['chain_id']:v['saved_steps_unreviewed'] for v in children.values()},
 'active_phase_all_live_workers_identity_exact':True,'active_phase_unreviewed_saved_files_are_completed_audits':False,
 'active_phase_root_review_closed':False,'active_phase_root_review_pending':True,'root_closure_sha256':None,
 'GPU_research_training_currently_active':True,'GPU_port_is_implemented_and_training':True,
 'current_GPU_training_active':True,'current_GPU_utilization_percent':99,'current_GPU_memory_used_MiB':4673,
 'current_GPU_memory_total_MiB':49140,'current_GPU_power_W':104.02,'current_GPU_resources_observed_at_utc':o['at_utc'],
 'active_phase_resource_observation':r,'max_gpu_workers':8,'threads_per_worker':2,
 'remote_project':'/home/ubuntu/ai_gt_gpu_20261003/warm_adaptation_research_v1',
 'active_phase_shortcheck_entry':str(check),'active_phase_shortcheck_entry_sha256':sha(check),
 'active_phase_shortcheck_command':['D:\\python\\python.exe','-X','utf8','-B',str(check)],
 'active_phase_remote_shortcheck_command':['D:\\python\\python.exe','-X','utf8','-B',str(check),'--remote'],
 'active_phase_source_and_native_runtime_immutable':True,'old_completed_drivers_must_not_restart':True,
 'latest_root_actual_live_review':str(rootobs),'latest_root_actual_live_review_sha256':sha(rootobs),
 'previous_closed_phase_authority':ref(closed),'active_phase_OFFICIAL_reward':False,
 'active_phase_official_feedback_is_policy_reward':False,'new_official_gain':False,
 'next_phase_status':'selected_warm_stage_has_become_current_actual_research','next_pipeline_status':'current_actual_running_not_future_proposal',
 'next_pipeline_GPU_research_training_active':True,'next_pipeline_GPU_training_active':True,
 'next_pipeline_research_launch_claimed':True,'next_pipeline_engineering_in_progress':False,
 'next_pipeline_actual_research_updates':0,'next_pipeline_actual_research_updates_alias_scope':'Audited complete0; current ongoing optimizer updates unknown.',
 'next_pipeline_current_worker_count':8,'next_pipeline_current_queued_count':4,'next_pipeline_source_freeze_status':'Root independent source/live admission finalized and native actually running'}
changed=[]
for name in ('CURRENT_STATE.json','SETTINGS.json'):
    p=TASK/name;shutil.copyfile(p,out/(name+'.before'));v=read(p)
    v.setdefault('mutable_metadata_history',[]).append({'at_utc':now,'previous_main_active_phase':v.get('active_phase'),
        'previous_main_authority':v.get('status_authority'),'previous_sha256':sha(p),'saved_previous_bytes':str(out/(name+'.before')),
        'previous_root_closure_sha256':v.get('root_closure_sha256'),'scope':'Closed SCARF108000/18/60+151 preserved as previous authority; current new warm protocol separate.'})
    v.update(updates);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');changed.append(ref(p))
p=TASK/'SUPERVISOR.txt';old=p.read_bytes();shutil.copyfile(p,out/'SUPERVISOR.txt.before')
text=(f'CURRENT ACTUAL WARM SCIENTIFIC RESEARCH ({o["at_utc"]}; metadata{now})\n'
 'Phase:followup_model_proposal_v1/warm_adaptation_research_v1. Unique nativecontroller7396 exactalive; snapshot19 attentionnull/closedfalse. Actual8 ownGPUworker identities exactalive,4fold2 pending,0auditprocess; cap8/thread2. New source/core/prospective6000/12arms frozen; no restart.\n'
 f'Actual source freeze:{freeze}\nSHA256:{sha(freeze)}\nImmutable snapshot:{o["immutable_snapshot"]["path"]}\nSHA256:{o["immutable_snapshot"]["sha256"]}\n'
 'GPU99%,4673/49140MiB,104.02W;aggregateCPU61.7%,freeRAM91252531200bytes at this snapshot. Workershaveunreviewed0/500/2000savedstatistics. Completed independentlyauditednewupdates0/savepoints0;ongoingactualoptimizerupdatesunknown.72000isadmittedbudget,notcompletion;inheritedSSL6000/head6000andCUDA42areseparate.\n'
 f'Read-only observation:{obsfile}\nSHA256:{sha(obsfile)}\nIndependent Root live review:{rootobs}\nSHA256:{sha(rootobs)}\n'
 f'Shortcheck:{check}\nDpython -X utf8 -B check_warm_phase.py [--remote]. Reads onlythisphase snapshot/source/recordedPIDs+aggregate;neverlaunch/audit/train/truth. No oldSAM/energy updater.\n'
 'All12new6000fixedpoints mustfreshsaved-audit before localowninner scoring. OfficialSP1reported96.5081negative/notpromoted remains separate,no officialscore reward. Humanlatestremaining3/otherCodex1. OldSCARF108000/18/60 closed151andalloldfrozenrecordsremainhistory.\n\n----- PRESERVED PRIOR SUPERVISION -----\n')
p.write_bytes(text.encode()+old);changed.append(ref(p))
receipt={'schema':'actual_warm_phase_mutable_metadata_activation_v1','at_utc':now,'observation':ref(obsfile),'Root_independent_observation':ref(rootobs),
 'changed':changed,'active_snapshot':o['immutable_snapshot'],'read_only_helper':ref(check),'new_training_or_audit_or_restart_calls':0,
 'source_or_old_frozen_record_changes':False,'completed_scientific_updates_claimed':0,'current_training_true_from_exact8live_ownidentities':True}
p=out/'RECEIPT.json';p.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps(ref(p),ensure_ascii=False))
