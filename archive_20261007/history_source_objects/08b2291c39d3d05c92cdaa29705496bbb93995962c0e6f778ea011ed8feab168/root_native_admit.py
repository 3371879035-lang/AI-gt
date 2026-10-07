import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROD = HERE.parent
CTRL = PROD.parent / 'controller_v1'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def ref(p):
    return {'path': str(p), 'sha256': sha(p)}

def save(name, obj):
    p = HERE / name
    with p.open('x', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    return ref(p)

handoff = read(CTRL / 'NATIVE_ADAPTER_HANDOFF.json')
gate = read(CTRL / 'NATIVE_ADAPTER_ENGINEERING_GATE.json')
delivery = read(HERE / 'SCIENTIFIC_SOURCE_DELIVERY.json')
source_review = read(PROD / 'ROOT_SOURCE_REVIEW_v1.json')
cuda = read(PROD / 'ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json')
assert gate['passed'] is True and gate['checks_run'] == 6 and gate['failures'] == 0
assert source_review['passed'] is True and cuda['passed'] is True
for name, expected in handoff['source_hashes'].items():
    assert sha(CTRL / name) == expected
for name, expected in handoff['reviewed_core_unchanged'].items():
    assert sha(CTRL / name) == expected
assert sha(HERE / 'FREEZE.json') == delivery['study_binding']['freeze_sha256']
for item in delivery['remote_upload_plan']:
    assert sha(item['local']) == item['sha256']
assert source_review['study_binding'] == {k: v for k, v in delivery['study_binding'].items() if k != 'freeze_sha256'}
review = save('ROOT_NATIVE_STATIC_REVIEW.json', {
    'schema': 'feature_stage_root_native_static_review_v1',
    'passed': True,
    'native_source_hashes': handoff['source_hashes'],
    'core_source_hashes': handoff['reviewed_core_unchanged'],
    'engineering_gate': ref(CTRL / 'NATIVE_ADAPTER_ENGINEERING_GATE.json'),
    'personally_reviewed': ['actual receipt completion and own identity before admission',
                           'full remote saved audit starts before local terminal transfer',
                           'middle state transfers are not scheduling dependencies',
                           'pending evidence restore without duplicate training or audit',
                           'all12 completed saved audits before local truth feedback',
                           'POSIX intent paths with unchanged core source'],
    'science_started': False,
    'official_upload_authorized': False,
})
admission = save('ROOT_LIVE_ADMISSION.json', {
    'schema': 'feature_stage_root_live_admission_v1',
    'simulation_only': False,
    'live_launch_authorized': True,
    'study_binding': delivery['study_binding'],
    'native_source_hashes': handoff['source_hashes'],
    'actual_FIT_engineering_passed': True,
    'CUDA_engineering_passed': True,
    'freshprocess_saved_audit_passed': True,
    'source_packet_environment_freeze_passed': True,
    'root_source_review': ref(PROD / 'ROOT_SOURCE_REVIEW_v1.json'),
    'root_CUDA_engineering': ref(PROD / 'ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json'),
    'root_native_static_review': review,
    'authorized_scope': 'Only bound independent 3fold four-arm SCARF study, fixed initial108000 actual updates; subsequent continuation requires actual observation-bound model decision.',
    'max_workers': 8,
    'threads_per_worker': 2,
    'query_truth_to_worker': False,
    'official_score_as_reward': False,
    'normal_completed_driver_restart': False,
})
print(json.dumps({'root_native_review': review, 'root_live_admission': admission}, ensure_ascii=False))
