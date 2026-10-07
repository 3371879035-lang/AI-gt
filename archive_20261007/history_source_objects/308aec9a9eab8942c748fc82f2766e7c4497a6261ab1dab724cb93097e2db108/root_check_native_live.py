import hashlib
import json
import sys
import time
from pathlib import Path
import psutil

HERE = Path(__file__).resolve().parent
CTRL = HERE.parent.parent / 'controller_v1'
sys.path.insert(0, str(CTRL))
from native_transport import NativeTransport

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

config_path = HERE / 'RUNTIME_CONFIG.json'
assert sha(config_path) == 'a95c3d691a63d6270d26bbe9cacfc923b2cc7780f09e9fdb8bb459a99ffda2f5'
config = read(config_path)
run = Path(config['run_directory'])
pointer = read(run / 'LATEST.json')
assert sha(pointer['path']) == pointer['sha256']
snapshot = read(pointer['path'])
driver = read(run / 'DRIVER_23972.json')['process_identity']
try:
    owned = psutil.Process(driver['pid'])
    if owned.create_time() != driver['create_time']:
        driver_status = 'PID_reused_no_cmdline_read'
    elif owned.exe() != driver['exe']:
        driver_status = 'own_executable_mismatch'
    else:
        assert owned.cmdline() == driver['cmdline']
        driver_status = 'own_identity_exact_alive' if owned.is_running() else 'own_identity_ended'
except psutil.NoSuchProcess:
    driver_status = 'confirmed_absent'
transport = NativeTransport(config['transport'], read(config['contract']['path']), run / 'mirror')
managed = snapshot['state']['managed']
statuses = transport.statuses(managed)
resources = transport.aggregate_resources()
controller = snapshot['state']['controller']['state']
report = {
    'schema': 'root_feature_native_actual_live_review_v1',
    'observed_at_unix': time.time(),
    'snapshot': pointer,
    'driver_identity': driver,
    'driver_status': driver_status,
    'actual_own_remote_statuses': statuses,
    'aggregate_resources': resources,
    'managed_children_at_snapshot': len(managed),
    'own_children_alive_at_observation': sum(r.get('alive') is True for r in statuses.values()),
    'outstanding_intents': len(controller['inflight']),
    'phase': controller['phase'],
    'attention': snapshot['state']['attention'],
    'checked_SSL_updates': sum(c['SSL_updates'] for c in controller['chains'].values()),
    'checked_head_updates': sum(c['head_updates'] for c in controller['chains'].values()),
    'research_started_not_claimed_completed': True,
    'quality_gain_or_official_score_claimed': False,
    'other_process_enumeration': False,
    'observer_metadata_repair': 'Initial read used controller snapshot envelope instead of nested state; no source, launch, training or model changed.',
}
out = HERE / ('ROOT_ACTUAL_LIVE_%d.json' % time.time_ns())
with out.open('x', encoding='utf-8', newline='\n') as f:
    f.write(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'review': {'path': str(out), 'sha256': sha(out)},
                  'driver': driver_status, 'phase': controller['phase'],
                  'own_alive': report['own_children_alive_at_observation'],
                  'outstanding': report['outstanding_intents'],
                  'attention': report['attention'], 'resources': resources}, ensure_ascii=False))
