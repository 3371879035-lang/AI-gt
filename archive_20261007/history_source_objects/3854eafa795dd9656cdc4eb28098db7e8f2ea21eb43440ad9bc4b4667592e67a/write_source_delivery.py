"""Save review metadata, not a freeze or an admission."""
import json
from pathlib import Path
from datetime import datetime, timezone
import adaptation_engine as e

SRC=Path(__file__).resolve().parent
BASE=SRC.parent
def ref(path):return {'path':str(path),'sha256':e.file_sha(path)}
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(name,value):
    path=BASE/name
    if path.exists():
        if read(path)==value:return ref(path)
        raise FileExistsError(path)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return ref(path)

core=e.source_bundle_hash()
api={
 'schema':'supervised_adaptation_model_API_v2','status':'SOURCE_IMPLEMENTED_CPU_CHECKED_NOT_FROZEN_NOT_ADMITTED',
 'proposal_sha256':e.PROPOSAL_SHA256,'core_source_sha256':core,
 'constructor':'AdaptationSession(parent_envelope, fit_x, fit_y, fit_ids, binding, arm, engineering_kind="synthetic_fixture", engineering_update_limit=8, device="cpu", admission=None)',
 'stage':'supervised_adaptation','state_schema':e.STATE_SCHEMA,
 'model':'Exact copied SCARF primitive architecture and physical head. No new width/learning-rate/seed recipe.',
 'binding_keys':sorted(e.BINDING_KEYS),'binding_note':'FIT packet SHA values are file hashes; actual tensor hashes and ordered IDs must additionally match the exact parent session. parent_complete_state_sha256 is the legacy structural tree digest. source_sha256 is the two-file core bundle.',
 'parent_schema':'feature_stage_worker_complete_state_v1','parent_session_schema':'feature_physical_head_complete_state_v1',
 'warm_endpoint':'Exact fixed SSL6000/head6000. No parent reinitialization, best-checkpoint rewind or refit of preprocessor/units/log-base.',
 'arms':{name:{'parent_arm':v[0],'lambda':v[1]} for name,v in e.ARMS.items()},
 'public_attributes':['rep','head','reference','reference_cache','v0','fit_x','fit_y','fit_ids','row_rng','opt',
                      'parameters','head_parameter_names','encoder_parameter_names','step','backward_calls',
                      'device','max_updates','admission_sha256','engineering_ledger'],
 'methods':{'predict':'predict(x): input must already be on the exact session device. Rowwise inference is supported; no implicit CPU fallback.',
            'update':'update(): one exact CPU row-generator batch, physical MAE plus fixed lambda*tether, clip5 then AdamW. Returns batch hash, group steps and stage clock; bookkeeping distinguishes all purposes.',
            'snapshot':'snapshot(): CPU-canonical complete tensor/state graph, live Python/NumPy/TorchCPU/all visible CUDA RNG for CUDA sessions, immutable original CUDA archive, optimizer groups and stable name mappings, runtime flags/gradients, reference/cache, clocks and bindings.',
            'restore':'restore(state): exact schema/config/input/source/device/reference/admission match; fixed original CUDA archive; complete optimizer, gradients, all live RNG, row generator and step restoration; digest must match restored snapshot. Runtime contract also binds versions, threads, deterministic mode, TF32 and cuDNN settings.'},
 'reference':'Reference/cache is constructed once from exact1468FIT inputs on the session device. Reference mean variance v0 is float64, >1e-12. Cache and v0 are detached and hash-bound; neither is refreshed on resume.',
 'optimizer':'Group0 preserves the exact old unnamed head group and moments/counter6000. Group1 appends encoder parameters in stable source order with absent initial moments. Names are separate snapshot mappings because PyTorch disallows mixing named and unnamed groups.',
 'RNG':'All initialization/device/cache operations precede final parent RNG restore. CPU sessions preserve CUDA bytes without execution. CUDA sessions require exactly one visible device matching parent archive, restore every original CUDA RNG, and save/restore live device RNG thereafter. CPU row generator is never reseeded.',
 'CUDA_backend_contract':'Before construction the future worker must enable deterministic algorithms and disable matmul TF32, cuDNN TF32 and cuDNN benchmark. The engine refuses incompatible flags and binds backend settings into complete snapshots/resume.',
 'purposes':{
   'synthetic_fixture':{'device':'cpu','updates':'0..16 engineering only; synthetic scope/IDs required'},
   'actual_FIT_zero_update':{'device':'cpu','updates':0},
   'cuda_engineering':{'device':'cuda:0','updates':'1..16, exactly signed budget; current CPU gate plus Root engineering admission and independent source freeze required; CUDA_gate ref must be null'},
   'scientific_adaptation':{'device':'cuda:0','updates':6000,'engineering_update_limit_argument':0,
                          'requires':'Exact future Root admission, source freeze, fixed study, actual CPU and CUDA engineering gate files; all SHA references verified before CUDA availability/init. No scientific mode is currently admitted.'}},
 'admission_keys':sorted(e.ADMISSION_KEYS),'admission_schema':'supervised_adaptation_admission_v1',
 'admission_ref_keys':['freeze','study_contract','root_admission','CPU_gate','CUDA_gate'],
 'future_gate_schemas':{
   'all_documents':'Every referenced JSON must bind proposal_sha256 and core_source_sha256 exactly. All refs are existing absolute regular files with verified SHA256; no boolean-only bypass.',
   'freeze':'schema=supervised_adaptation_source_freeze_v1; actual future immutable source manifest. No such freeze has been created here.',
   'study_contract':'schema=supervised_adaptation_study_contract_v1, target_updates; scopes[scope] contains FIT_features_sha256/FIT_targets_sha256/ordered_FIT_ids_sha256 and parents[parent_arm] checkpoint_sha256/complete_state_sha256.',
   'root_admission':'schema=supervised_adaptation_root_admission_v1, status=ADMITTED, kind, target_updates, scopes, arms, permitted_devices; bound_refs must equal exact non-root reference SHA mapping, including CUDA_gate for scientific mode.',
   'CPU_gate':'schema=supervised_adaptation_CPU_engineering_gate_v1, passed=true; must bind current final source/proposal, not older successful source version.',
   'CUDA_gate':'schema=supervised_adaptation_CUDA_engineering_gate_v1, passed=true; actual CUDA evidence required for scientific mode. This gate remains absent and unverified.'},
 'checkpoint_entry':'torch.save(session.snapshot(), new_absolute_path). Caller must bind file SHA plus tree_hash(snapshot); no overwrite. Before loading, verify exact source/input/admission/parent file hashes. Load CPU-canonical data with torch.load(map_location="cpu", weights_only=False) only from authenticated internal artifacts, construct same device/session and restore.',
 'saved_decoder_entry':{'file':str(SRC/'actual_stage0_audit.py'),
   'main':'D:\\python\\python.exe -X utf8 -B actual_stage0_audit.py --report NEW_OWN_REPORT.json',
   'fresh':'D:\\python\\python.exe -X utf8 -B actual_stage0_audit.py --decode-request SIGNED_REQUEST.json',
   'scope':'Implemented CPU actual-FIT stage0 zero-update disk decoder only. Production CUDA/query-feature saved decoder belongs to sibling integration and must use fresh audit capsules.'},
 'capsule_isolation':'Training private capsules may contain only FIT features, FIT targets, exact parent and source/admission metadata. Query features belong only to a fresh saved audit capsule; no query truth is permitted remotely.',
 'paired_identity_note':'Within a production parent pair, compare numeric model/optimizer/reference/cache/RNG/name mappings exactly. The arm, lambda and arm-specific admission digest are declared identity metadata differences; budgets, bindings and allocations must match.',
 'unimplemented_interfaces':['Sibling production worker/controller/scorer/transport integration'],
 'unverified_interfaces':['Actual CUDA execution/cost/determinism','Live CUDA full-state restoration',
                          'Production signed admission and6000-stage integration'],
 'performed':{'SSH':False,'transfer':False,'CUDA_execution':False,'freeze':False,'scientific_training':False},
}
api_ref=write('MODEL_API_v2.json',api)
synthetic=read(SRC/'CPU_SYNTHETIC_TEST_RESULT_v6.json')
actual=read(BASE/'CPU_ACTUAL_FIT_STAGE0_AUDIT_v3.json')
assert synthetic['status']=='passed' and synthetic['source_bundle_sha256_before']==synthetic['source_bundle_sha256_after']==core
assert actual['passed'] and actual['source_sha256']==core
counts=[]
for path in sorted(SRC.glob('CPU_SYNTHETIC_TEST_RESULT_v*.json')):
    v=read(path);counts.append({'artifact':ref(path),'status':v['status'],
        'engineering_optimizer_steps':v.get('all_engineering_optimizer_steps_observed'),
        'engineering_backward_calls':v.get('all_engineering_backward_calls_observed'),
        'adaptation_fixture_updates':v['synthetic_adaptation_optimizer_updates_executed'],
        'measurement_note':('All optimizer/backward calls instrumented' if 'all_engineering_optimizer_steps_observed' in v
                            else 'Earliest failed run measured adaptation updates only; primitive/oracle total is unavailable.')})
old_proposal=BASE.parent/'feature_contrastive_v1/MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'
assert e.file_sha(old_proposal)=='ab1460c34c4e95fe2abd38810d233e93a2eea9f679fbc52e8e8c3bf35f205026'
assert e.file_sha(BASE.parent/'feature_contrastive_v1/production_v1/feature_model.py')=='a6964a7dc4728b626ecb4dc4abbad6aef575d1e67b2cf559933545a052d53694'
assert e.file_sha(BASE.parent/'feature_contrastive_v1/production_v1/stage_engine.py')=='aad4e0f3c449aaec842ac2ec87db98934f3b77c6898ae43fd094864f041e01d9'
assert e.file_sha(BASE.parent/'feature_contrastive_v1/production_v1/research_worker.py')=='8fac4d63a746cae645fa972563f4028ad8a71bb69c476c6adcbaf4f5f5a30b10'
assert e.file_sha(BASE.parent/'feature_contrastive_v1/production_v1/saved_audit.py')=='43cd30b4ae80ed7f9de4365825d72b05a08ee9f6eb62a2a90041db1910bb8f70'
source_refs=[ref(path) for path in sorted(SRC.glob('*.py'))]
delivery={
 'schema':'supervised_adaptation_reviewable_source_delivery_v2','at_utc':datetime.now(timezone.utc).isoformat(),
 'status':'IMPLEMENTED_CPU_ENGINEERING_PASS_CUDA_SOURCE_ONLY_NOT_FROZEN_NOT_ADMITTED_NOT_TRAINED',
 'proposal':ref(BASE/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json'),'core_source_sha256':core,
 'source_files':source_refs,'model_API':api_ref,
 'CPU_synthetic_gate':ref(SRC/'CPU_SYNTHETIC_TEST_RESULT_v6.json'),
 'CPU_actual_FIT_stage0_gate':ref(BASE/'CPU_ACTUAL_FIT_STAGE0_AUDIT_v3.json'),
 'CPU_tests_passed':synthetic['tests_run'],'actual_signed_parents':6,'same_state_forks':12,'fresh_saved_decodes':12,
 'all_engineering_attempts':counts,
 'known_instrumented_engineering_optimizer_steps':sum(v['engineering_optimizer_steps'] for v in counts if v['engineering_optimizer_steps'] is not None),
 'known_instrumented_engineering_backward_calls':sum(v['engineering_backward_calls'] for v in counts if v['engineering_backward_calls'] is not None),
 'all_attempt_engineering_optimizer_steps':None,'all_attempt_engineering_backward_calls':None,
 'counter_limit':'First failed attempt measured zero adaptation updates but did not instrument all primitive backward calls. Final successful run has exact22 engineering optimizer steps and24 backward calls, all separate from research.',
 'actual_FIT_optimizer_updates':0,'actual_FIT_backward_calls':0,
 'scientific_optimizer_updates':0,'scientific_backward_calls':0,
 'initial_failures_preserved':True,'old_source_and_gate_unchanged':True,
 'CUDA_source_implemented':True,'CUDA_source_executed':False,'CUDA_RNG_restoration_live_verified':False,
 'new_source_freeze_created':False,'new_admission_created':False,'SSH':False,'remote_transfer':False,'new_training':False,
 'implementation_defects_fixed':['Mixed named/unnamed optimizer groups','Unbound archived CUDA RNG bytes'],
 'numerical_limits':synthetic['numerical_observations'],
 'interfaces_remaining':api['unimplemented_interfaces'],'verification_remaining':api['unverified_interfaces'],
 'future_metrics':None,'official_score':None,
}
delivery_ref=write('ENGINEERING_SOURCE_DELIVERY_v2.json',delivery)
print(json.dumps({'API':api_ref,'delivery':delivery_ref,'core_source_sha256':core},ensure_ascii=False,indent=2))
