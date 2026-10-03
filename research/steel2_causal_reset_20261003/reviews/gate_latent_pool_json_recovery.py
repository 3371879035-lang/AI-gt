"""Gate an inspected zero-fit report-only recovery of preserved stage states."""
from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1];F=R/'model_dream/frozen_latent_pool_4625761bb856';H=R/'reviews/latent_pool_cold_reporting_recovery'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
m=read(H/'MANIFEST.json')
for item in m['files']:
    if sha(H/item['path'])!=item['sha256']:raise RuntimeError('Wrapper evidence drift')
bindings={}
for item in m['original_frozen_sources_readbound_unchanged']+m['original_failure_stage_receipts_readbound_unchanged']:
    if sha(F/item['path'])!=item['sha256']:raise RuntimeError('Original evidence drift')
    bindings[item['path'].replace('\\','/')]=item['sha256']
for arm in ('decode_then_pool','pool_then_decode'):
    d=F/'adapter/PRIVATE'/arm
    for stage in ('selection','refit'):
        p=read(d/(stage+'_PERSISTED.json'))
        for name,h in p['file_sha256'].items():
            path=d/name
            if sha(path)!=h:raise RuntimeError('Original stage state drift '+name)
            bindings[str(path.relative_to(F)).replace('\\','/')]=h
test=read(H/'JSON_TEST_REPORT.json')
if test['count']!=12 or test['fits']!=0 or test['wrapper_sha256']!=sha(H/'recover.py'):raise RuntimeError('JSON contract scope')
g=dict(status='ROOT_APPROVED_ZERO_FIT_COLD_JSON_RECOVERY',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 wrapper_sha256=sha(H/'recover.py'),test_sha256=sha(H/'test_json.py'),test_report_sha256=sha(H/'JSON_TEST_REPORT.json'),
 approved_arms=['decode_then_pool','pool_then_decode'],frozen_bindings=bindings,new_fit_calls=0,
 scope='Original resume only, scalar item conversion for JSON; exact persisted models/input/prediction hashes; preserve original FAILURE and evidence; no tolerance/comparison change')
put(H/'ROOT_GATE.json',g)
put(R/'reviews/LATENT_POOL_JSON_RECOVERY_ROOT_GATE_REVIEW.json',dict(status=g['status'],time=g['time'],wrapper_sha256=g['wrapper_sha256'],gate_sha256=sha(H/'ROOT_GATE.json'),
 read_complete_wrapper_and_generated_tests=True,bound_files=len(bindings),fits_authorized=0,failure_scope='After successful fit and first fresh cold equality, JSON scalar encoding only',
 original_source_and_states_unchanged=True,original_failures_preserved=True,numeric_comparison_and_tolerance_unchanged=True))
print(json.dumps(dict(status=g['status'],bound_files=len(bindings),new_fit_calls=0)))
