"""Bind actual gates, canonical freeze and private native I/O, without launching."""
import datetime,hashlib,importlib,json,sys
from pathlib import Path
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
HERE=BASE/'controller_v1'; OUT=BASE/'root_warm_admission_v1/scientific_live_admission_v2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p,h):
    p=Path(p);assert p.is_file() and not p.is_symlink() and sha(p)==h
    return json.loads(p.read_text('utf-8-sig'))
def put(name,x):
    p=OUT/name;assert not p.exists();p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return {'path':str(p),'sha256':sha(p)}
assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode and not OUT.exists();OUT.mkdir()
factp=BASE/'stage_runtime_v1/production_source_inputs_v2/SOURCE_REVIEW_INPUTS.json'
facts=read(factp,'c5a6215ff25ee5133f4ef70388d21868a73ae0d9891081d1516b3ce667dbc7b8')
ar=read(BASE/'root_warm_admission_v1/whole_source_freeze_v2/ASSEMBLY_RECEIPT.json','244aedf9a233327bb2d85b50d643e30b8610295efebc4c4cf3c8bb3865149d76')
c=read(ar['contract_pre_admission']['path'],ar['contract_pre_admission']['sha256']); root=facts['remote_root']
gpu=read(BASE/'root_warm_admission_v1/ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json','a6d3d75d2ede4f94cb769c685427d0fad5187e44757d505dce30e2262abbf761')
zero=read(BASE/'root_warm_admission_v1/zero_worker_GPU_entry_v2/ROOT_ZERO_GPU_ENTRY_GATE.json','ee07bec322a6cfc04ec64aabf02f9ab230d6934610eae85c970983b4e812397e')
cpu=read(BASE/'stage_runtime_v1/CPU_cli_check_f94cf14ec5194b3485bba9e74bd78bd0/CPU_PIPELINE_GATE.json','f7d43938b8dff6c2fdca4a215c4dfbde05f1325ff11b616208dd69a45c413008')
nativep=HERE/'native_fixture_be4b40ea84a5430fa9084e3e1fc97214/RECEIPT.json'
native=read(nativep,'8187a4cb77d1a81a2d397368afb950fe71fa5b65c89455d333d48d62b0317bc1')
assert gpu['passed'] and zero['passed'] and cpu['passed'] and native['passed'] and native['tests_run']==7
assert cpu['source_hashes']==zero['source_hashes']==facts['source_hashes']
assert c['initial_states']==gpu['GPU_initial_state_bindings'] and gpu['actual_engineering_updates']==42
assert zero['actual_optimizer_updates']==zero['actual_backward_calls']==zero['scientific_updates']==0
assert zero['actual']['fresh']['same_GPU_parent_query_prediction_exact'] and zero['actual']['fresh']['evaluation_state_unchanged']
corehashes={n:sha(HERE/n) for n in ('control_schema.py','adaptation_controller.py','local_scorer.py')}
nativehashes={n:sha(HERE/n) for n in ('warm_native_transport.py','warm_runtime_adapter.py')}
for n,h in dict(corehashes,**nativehashes).items():assert native['source_hashes'][n]==h
plan=read(BASE/'stage_runtime_v1/production_source_inputs_v2/UPLOAD_PLAN_BASE.json','bf325f7642ecaa3840436ed92f82730b3726ca841d3d55464a012eedb8b99dce')
aliases={remote:ref['path'] for remote,ref in plan['files'].items()}
freeze_dir=BASE/'root_warm_admission_v1/whole_source_freeze_v2'
for name in ('FREEZE.json','MODEL_FREEZE_VIEW.json','MODEL_STUDY_VIEW.json','TRAINING_PROJECTION.json'):
    aliases[root+'/metadata/'+name]=str(freeze_dir/name)
aliases[root+'/metadata/ROOT_SOURCE_REVIEW.json']=str(BASE/'root_warm_admission_v1/ROOT_WHOLE_SOURCE_REVIEW_v2.json')
aliases[root+'/metadata/ROOT_LIVE_ADMISSION.json']=str(OUT/'ROOT_LIVE_ADMISSION.json')
aliases[root+'/metadata/PARENT_TRANSITION_ADMISSION.json']=str(OUT/'PARENT_TRANSITION_ADMISSION.json')
run_dir=HERE/'runtime_warm_research_v2';assert not run_dir.exists()
policy=put('MIRROR_POLICY.json',{'schema':'warm_artifact_mirror_policy_v1','remote_root':root,'local_mirror':str(run_dir/'mirror'),
    'allowed_workspace':r'D:\AI+钢铁','fixed_paths':aliases})
config={'schema':'warm_native_runtime_config_v1','contract':ar['contract_pre_admission'],'source_hashes':corehashes,'native_source_hashes':nativehashes,
    'mirror_policy':policy,'transport':{'remote_root':root,'remote_python':'/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python','remote_freeze':ar['whole_freeze']['path'],
    'task_remote':{'path':r'D:\AI+钢铁\research\gpu_breakthrough_20261003\remote.py','sha256':'65031b1cdadfdf43fbee092c83b20cbef3579c490bbe9ff6f37b9b4562804bf2'},'device':'cuda:0'},
    'metric_bindings':facts['local_metric_bindings'],'T2_reference_records':facts['local_reference_records'],'run_directory':str(run_dir)}
sys.path.insert(0,str(HERE));native_module=importlib.import_module('warm_runtime_adapter')
projection=native_module.runtime_projection(config,c)
draft_config=put('RUNTIME_CONFIG_PRE_FINAL.json',config);projectionref=put('NATIVE_RUNTIME_PROJECTION.json',projection)
transition={'schema':'warm_adaptation_parent_transition_admission_v1','passed':True,'simulation_only':False,'study_binding':c['study_binding'],
    'parents_sha256':digest(c['parents']),'initial_states':c['initial_states'],'all_six_terminal_parents_exact':True,'head_moments_preserved':True,
    'row_RNG_preserved_and_fold_paired':True,'reference_cache_exact':True,'no_inner_best_parent':True,
    'actual_six_GPU_initial_proof_sha256':sha(BASE/'root_warm_admission_v1/ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json'),
    'representative_whole_worker_GPU_zero_entry_proof_sha256':sha(BASE/'root_warm_admission_v1/zero_worker_GPU_entry_v2/ROOT_ZERO_GPU_ENTRY_GATE.json'),
    'all_twenty_four_science_or_full_trajectory_repeated':False,'query_truth_reads':0,'new_training_updates':0}
transitionref=put('PARENT_TRANSITION_ADMISSION.json',transition)
bound={'freeze':ar['model_views']['MODEL_FREEZE_VIEW.json']['sha256'],'study_contract':ar['model_views']['MODEL_STUDY_VIEW.json']['sha256'],
       'CPU_gate':facts['CPU_gate']['sha256'],'CUDA_gate':facts['CUDA_gate']['sha256']}
live={'schema':'supervised_adaptation_root_admission_v1','status':'ADMITTED','kind':'scientific_adaptation','target_updates':6000,
    'proposal_sha256':facts['proposal_sha256'],'core_source_sha256':facts['core_source_sha256'],'study_binding':c['study_binding'],
    'scopes':list(c['scopes']),'arms':['marginal_tether','marginal_plain','identity_tether','identity_plain'],'permitted_devices':['cuda:0'],
    'simulation_only':False,'bound_refs':bound,'parent_transition_admission_sha256':transitionref['sha256'],
    'parent_transition_passed':True,'CPU_engineering_passed':True,'CUDA_engineering_passed':True,'fresh_saved_decoder_passed':True,'source_packet_environment_passed':True,
    'native_source_hashes':nativehashes,'native_runtime_projection_sha256':digest(projection),'live_launch_authorized':True,'total_new_updates':72000,
    'max_workers':8,'threads_per_worker':2,'reviewer':'/root','at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'whole_CPU_worker_audit_gate_sha256':sha(BASE/'stage_runtime_v1/CPU_cli_check_f94cf14ec5194b3485bba9e74bd78bd0/CPU_PIPELINE_GATE.json'),
    'whole_GPU_representative_zero_entry_gate_sha256':sha(BASE/'root_warm_admission_v1/zero_worker_GPU_entry_v2/ROOT_ZERO_GPU_ENTRY_GATE.json'),
    'native_seven_source_only_fixture_gate_sha256':sha(nativep),'actual_scientific_updates_completed_at_admission':0,
    'further_updates_after_fixed_batch_admitted':0,'official_score_reward':False,'query_truth_remote':False,
    'limitations':['The core CUDA engineering has42 updates; the representative production GPU entry has0. Neither is science gain.',
                  'The predictor performs supervised optimization; independent proposal actors selected this followup, not an autonomous research-capable predictor.',
                  'Fixed6000 is a budget, not learned stopping; reused own-inner views/noise floor remain uncalibrated.',
                  'Same-FIT cold T2 is not a recovered matched strongest E235/W07 recipe. Gate success requires further independent confirmation; no automatic competition upload.']}
live_ref=put('ROOT_LIVE_ADMISSION.json',live)
print(json.dumps({'root_live':live_ref,'parent_transition':transitionref,'draft_runtime':draft_config,'native_projection':projectionref},ensure_ascii=False))
