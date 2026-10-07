"""Root's actual source-only review; never a live scientific admission."""
import ast, datetime, hashlib, json, sys
from pathlib import Path
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p,h):
    p=Path(p);assert p.is_file() and not p.is_symlink() and sha(p)==h
    return json.loads(p.read_text('utf-8-sig'))
def ref(p,h):return {'path':str(p),'sha256':h}
assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode
facts_path=BASE/'stage_runtime_v1/production_source_inputs_v2/SOURCE_REVIEW_INPUTS.json'
facts=read(facts_path,'c5a6215ff25ee5133f4ef70388d21868a73ae0d9891081d1516b3ce667dbc7b8')
assembly_path=BASE/'stage_runtime_v1/capsule_assembly_v2/CAPSULE_ASSEMBLY.json'
assembly=read(assembly_path,'cdd616b667f4eab8a8973c1e35a44a465d53b3aa3371b0717e1f14980f6d083e')
cpu_path=BASE/'stage_runtime_v1/CPU_cli_check_f94cf14ec5194b3485bba9e74bd78bd0/CPU_PIPELINE_GATE.json'
cpu=read(cpu_path,'f7d43938b8dff6c2fdca4a215c4dfbde05f1325ff11b616208dd69a45c413008')
closure_path=BASE/'static_review_v1/FIXED_BLOCKER_CLOSURE_v2.json'
closure=read(closure_path,'b489deffd9724acb55920dd339a3173c30ba8ed1e231ab9e9c3dbab9620f48cc')
gpu_path=BASE/'root_warm_admission_v1/ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json'
gpu=read(gpu_path,'a6d3d75d2ede4f94cb769c685427d0fad5187e44757d505dce30e2262abbf761')
assert facts['source_hashes']==assembly['source_hashes']==cpu['source_hashes']
assert facts['study_binding']['source_bundle_sha256']==assembly['source_bundle_sha256']==cpu['source_bundle_sha256']=='d45b4315935e3eb9257d3a6ec054273e3a9ba008daf911c2cb387e166ce7a655'
assert facts['study_binding']['model_bundle_sha256']==gpu['core_source_sha256']=='ef07ad263b0fbaaf474c10d0fb5f0b6e14140e7c21e3d799a0f5ceed116afda4'
assert cpu['passed'] and cpu['actual_FIT_optimizer_updates']==cpu['actual_FIT_backward_calls']==cpu['query_truth_reads']==0 and not cpu['CUDA_initialized']
assert gpu['passed'] and gpu['actual_engineering_updates']==42 and gpu['scientific_updates']==0
for capref in assembly['capsules'].values():
    cap=Path(capref['path']);assert sha(cap/'CAPSULE.json')==capref['manifest_sha256']
    m=json.loads((cap/'CAPSULE.json').read_text('utf-8-sig'))
    assert m['source_hashes']==facts['source_hashes']
    assert {p.name for p in cap.iterdir()}==set(m['files'])|set(m['source_hashes'])|{'CAPSULE.json'}
    assert ('query.pt' in m['files'])==(m['kind']=='audit')
    for n,h in m['source_hashes'].items():
        assert sha(cap/n)==h;ast.parse((cap/n).read_text('utf-8'))
    for n,h in m['files'].items():assert sha(cap/n)==h
value={'schema':'warm_adaptation_root_source_review_v1','passed':True,'reviewer':'/root','at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'source_hashes':facts['source_hashes'],'study_binding':facts['study_binding'],
       'source_inputs':ref(facts_path,sha(facts_path)), 'current_capsule_assembly':ref(assembly_path,sha(assembly_path)),
       'current_actual_CPU_worker_and_fresh_decoder_gate':ref(cpu_path,sha(cpu_path)),
       'independent_static_guard_order_closure':ref(closure_path,sha(closure_path)),
       'actual_core_CUDA_and_independent_saved_FIT_gate':ref(gpu_path,sha(gpu_path)),
       'root_personally_read_complete_worker_saved_audit_model_guard_and_projection':True,
       'six_FIT_only_training_capsules_and_six_separate_query_feature_audit_capsules_hash_checked':True,
       'actual_six_GPU_initial_cache_v0_optimizer_bindings_required':True,
       'ef07_core_unchanged':True,'pre_CUDA_actual_file_hash_admission_order_repaired':True,
       'nonself_freeze_view_root_contract_DAG_reviewed':True,
       'whole_worker_GPU_zero_entry_still_requires_separate_actual_gate':True,
       'live_launch_authorized':False,'scientific_training_updates':0,'models_constructed_by_this_script':0,'query_truth_reads':0,
       'limitations':['Source review is not live admission or a scientific score.', 'Core CUDA42 and CPU worker0 do not by themselves prove the full production GPU query path.',
                      'Actual same-FIT cold T2 reference is not a reconstructed matched E235/W07 strongest recipe.', 'Fixed batch and reused development folds have no independently calibrated noise floor.']}
dst=BASE/'root_warm_admission_v1/ROOT_WHOLE_SOURCE_REVIEW_v2.json';assert not dst.exists()
dst.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
print(json.dumps(ref(dst,sha(dst)),ensure_ascii=False))
