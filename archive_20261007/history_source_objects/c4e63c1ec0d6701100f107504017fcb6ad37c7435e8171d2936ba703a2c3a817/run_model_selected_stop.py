import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
CONTROL = BASE / 'controller_v1'
RUNTIME = CONTROL / 'runtime_research_d13b0266d6154b1c8ba590b6c1661970'
REVIEW = BASE / 'production_v1/decision_review_6000_v1'
DEST = BASE / 'production_v1/root_native_stop_consumption_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verified(ref):
    assert sha(ref['path']) == ref['sha256'], ref['path']
    return read(ref['path'])


delivery_ref = {'path': str(REVIEW / 'MODEL_STOP_DELIVERY.json'), 'sha256': '97ec172e420481ad6a3771d7c21333f541ee8bbeb817d713a1e5efb7a0c8d321'}
delivery = verified(delivery_ref)
decision = verified(delivery['decision'])
verified(delivery['primary_summary'])
verified(delivery['pure_validation'])
assert decision['action'] == 'stop' and decision['from_step'] == 6000 and decision['to_step'] is None
assert decision['selected_by'] == 'independent_model_agent_gpu_next_structure_scout'
assert decision['new_training_updates_admitted'] == 0 and not decision['primary_gate']['passed']
before_ref = {'path': str(RUNTIME / 'snapshots/00000147.json'), 'sha256': '350279fb8c79f54c8060b31af3dc0903700b758d796959ec0c91ed9833390424'}
before = verified(before_ref)
assert read(RUNTIME / 'LATEST.json') == before_ref
old_runtime = before['state']
old_control = old_runtime['controller']['state']
assert old_control['phase'] == 'await_model_decision'
assert not old_runtime['managed'] and not old_control['inflight'] and not old_runtime['awaiting_audit']
assert not old_runtime['attention'] and not old_runtime['closed']
source_pins = {
    CONTROL / 'runtime_adapter.py': '8e27f8c16ff424fcbf14ce448eb8017b83548fbe6105659911616e42e08b0b05',
    CONTROL / 'stage_controller.py': 'cfa3a33193ea10c9a8e004b8ba96e9d1622ffaec7c241b2ec952607b31a858f8',
    CONTROL / 'native_transport.py': '3431fe00c95d30612194bc7f3f60491fd9a9a998180204baa40f3412451f582d',
    BASE / 'production_v1/scientific_freeze_v1/RUNTIME_CONFIG.json': 'a95c3d691a63d6270d26bbe9cacfc923b2cc7780f09e9fdb8bb459a99ffda2f5',
    BASE / 'production_v1/scientific_freeze_v1/STUDY_CONTRACT.json': '118f668ba25121ffe2b5a670b432889648c6fd34d65a76e310178756b1e7865b',
    BASE / 'production_v1/scientific_freeze_v1/FREEZE.json': '676684084b421be144cbab91e3daa8e637bf794f26e86ca850dcc8e360c17eab',
    BASE / 'production_v1/feature_model.py': 'a6964a7dc4728b626ecb4dc4abbad6aef575d1e67b2cf559933545a052d53694',
    BASE / 'production_v1/stage_engine.py': 'aad4e0f3c449aaec842ac2ec87db98934f3b77c6898ae43fd094864f041e01d9',
}
for path, expected in source_pins.items():
    assert sha(path) == expected, str(path)
argv = [str(Path('D:/python/python.exe')), '-X', 'utf8', '-B', str(CONTROL / 'runtime_adapter.py'),
        '--config', str(BASE / 'production_v1/scientific_freeze_v1/RUNTIME_CONFIG.json'),
        '--config-sha', source_pins[BASE / 'production_v1/scientific_freeze_v1/RUNTIME_CONFIG.json'],
        '--resume-snapshot', before_ref['path'], '--resume-snapshot-sha', before_ref['sha256'],
        '--decision', delivery['decision']['path'], '--decision-sha', delivery['decision']['sha256'], '--once']
assert argv == delivery['root_execution_argv']
assert not DEST.exists()
DEST.mkdir()
(DEST / 'ROOT_ADMISSION.json').write_text(json.dumps({'at_utc': datetime.now(timezone.utc).isoformat(), 'selection_origin': decision['selected_by'], 'decision': delivery['decision'], 'before': before_ref, 'argv': argv, 'zero_update_only': True}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
result = subprocess.run(argv, cwd=str(BASE), text=True, encoding='utf-8', capture_output=True, timeout=60)
(DEST / 'native.stdout.txt').write_text(result.stdout, encoding='utf-8')
(DEST / 'native.stderr.txt').write_text(result.stderr, encoding='utf-8')
assert result.returncode == 0, result.stderr
summary = json.loads(result.stdout.strip().splitlines()[-1])
after_ref = read(RUNTIME / 'LATEST.json')
after = verified(after_ref)
new_runtime = after['state']
new_control = new_runtime['controller']['state']
assert summary['phase'] == new_control['phase'] == 'stopped_fixed_recipe'
assert summary['closed'] and new_runtime['closed']
assert not new_runtime['managed'] and not new_control['inflight'] and not new_runtime['awaiting_audit']
assert not new_runtime['attention']
assert new_control['chains'] == old_control['chains']
assert new_runtime['attempted_launches'] == old_runtime['attempted_launches']
assert summary['audited_SSL_updates'] == 36000 and summary['audited_head_updates'] == 72000
for path, expected in source_pins.items():
    assert sha(path) == expected, str(path)
assert sha(before_ref['path']) == before_ref['sha256']
report = {
    'schema': 'root_native_model_selected_zero_update_stop_consumption_v1',
    'at_utc': datetime.now(timezone.utc).isoformat(), 'decision': delivery['decision'],
    'decision_origin_independent_model_agent': True, 'before': before_ref, 'after': after_ref,
    'summary': summary, 'new_optimizer_updates': 0, 'new_worker_or_audit_launches': 0,
    'all_chain_artifacts_unchanged': True, 'original_147_preserved': True,
    'frozen_sources_contract_and_config_unchanged': True,
    'driver_identity': new_runtime['controller_driver'],
    'normal_completed_training_driver_restarted': False,
    'official_feedback_used': False,
    'whole60_extended_curve_root_review_claimed': False,
}
path = DEST / 'ROOT_NATIVE_STOP_CONSUMPTION.json'
path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'report': str(path), 'sha256': sha(path), 'after': after_ref, 'summary': summary}, ensure_ascii=False))
