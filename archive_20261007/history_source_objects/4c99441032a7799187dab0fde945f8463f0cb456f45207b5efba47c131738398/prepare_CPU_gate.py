"""Root core evidence review. No model construction, truth load or transport."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, sys

BASE = Path(__file__).resolve().parent.parent
CORE = 'ef07ad263b0fbaaf474c10d0fb5f0b6e14140e7c21e3d799a0f5ceed116afda4'
PROPOSAL = '3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok, msg):
    if not ok: raise ValueError(msg)
def bound(p, h):
    require(p.is_file() and not p.is_symlink() and sha(p)==h, 'Changed signed evidence: '+str(p))
    return json.loads(p.read_text('utf-8-sig'))

require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode, 'UTF8 no bytecode')
delivery=bound(BASE/'ENGINEERING_SOURCE_DELIVERY_v2.json','953611ebbf4726eb339c693ed3f145feeca57cfc9c34dbe9f52dc6255f4c9f1c')
require(delivery['core_source_sha256']==CORE, 'Core signed identity')
for item in delivery['source_files']:
    p=Path(item['path']); require(p.resolve().is_relative_to(BASE.resolve()), 'Own source scope')
    require(sha(p)==item['sha256'], 'Source changed '+p.name)
    compile(p.read_text('utf-8-sig'), str(p), 'exec')
proposal=bound(BASE/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json',PROPOSAL)
cpu=delivery['CPU_synthetic_gate']; actual=delivery['CPU_actual_FIT_stage0_gate']
test=bound(Path(cpu['path']),cpu['sha256']); stage=bound(Path(actual['path']),actual['sha256'])
require(test['status']=='passed' and test['tests_run']==13 and not test['failures']
        and not test['errors'] and stage['passed'] is True, 'Final CPU gate failure')
require(delivery['CPU_tests_passed']==13 and delivery['actual_signed_parents']==6
        and delivery['same_state_forks']==12 and delivery['fresh_saved_decodes']==12, 'Required CPU scope')
require(delivery['actual_FIT_optimizer_updates']==delivery['scientific_optimizer_updates']==0
        and stage['actual_FIT_optimizer_updates']==0, 'CPU actual stage0 may not train')
out=BASE/'root_warm_admission_v1'/'ROOT_CPU_ENGINEERING_GATE.json'
require(not out.exists(), 'Preserve earlier Root evidence')
value=dict(schema='supervised_adaptation_CPU_engineering_gate_v1',passed=True,
    at_utc=datetime.now(timezone.utc).isoformat(),reviewer='/root',proposal_sha256=PROPOSAL,
    core_source_sha256=CORE,source_delivery={'path':str(BASE/'ENGINEERING_SOURCE_DELIVERY_v2.json'),
    'sha256':sha(BASE/'ENGINEERING_SOURCE_DELIVERY_v2.json')},CPU_synthetic_gate=cpu,
    CPU_actual_FIT_stage0_gate=actual,root_source_read=True,CPU_final_13_tests=True,
    six_actual_parent_twelve_CPU_stage0_and_freshprocess_decodes=True,
    root_metadata_precheck_repair='First attempt read a nonexistent passed key in the synthetic report; actual schema uses status=passed. Failed before writing gate or doing any model work. Model source and CPU evidence unchanged.',
    CUDA_execution=False,CUDA_passed=False,scientific_updates=0,
    scope='Mathematical core and signed CPU evidence only; not the sibling pipeline freeze or a live training admission.',
    reviewed_mathematics=['Task gradients reach encoder and physical head',
        'Detached fixed FIT reference/cache/v0; mean includes32 coordinates once',
        'Head AdamW moments and step6000 retained; fresh encoder group appended',
        'CPU/allCUDA RNG and row sampler snapshot/restore interfaces',
        '0/.01 factorial and raw FIT units/preprocessing preserved'],
    limits=['Actual CUDA execution/restoration and cost unverified',
        'CPU reference tensor hashes cannot be substituted for GPU initial bindings',
        'Whole worker/controller/transport independent freeze still required',
        'Engineering passage is not generalization evidence or official score'])
out.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
print(json.dumps({'path':str(out),'sha256':sha(out),'passed':True,'training_updates':0},ensure_ascii=False))
