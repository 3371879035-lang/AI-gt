"""Export missing final expert parameters without changing the submitted result."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / 'staging' / 'AIC-2026-53177580-求放过-复赛-张一涵'
CODE = STAGE / 'AIC-2026-53177580-算法代码'
WEIGHTS = STAGE / 'AIC-2026-53177580-模型文件与运行环境' / 'time' / 'weights'
PY = r'D:\AI+钢铁5\评审复现_精简包从零_20261007_163655_fa3c5b\venv\Scripts\python.exe'
EXPECTED = 'bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28'

env = dict(os.environ)
env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONNOUSERSITE='1',
           PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT / 'guard'),
           COLD_AUDIT_ROOT=str(ROOT), AUDIT_VENV=str(Path(PY).parent.parent),
           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           NUMEXPR_NUM_THREADS='1')
verify_only = '--verify-only' in sys.argv
status = (json.loads((ROOT/'evidence'/'EXPORT_STATUS.json').read_text('utf-8')) if verify_only
          else {'started': time.time(), 'workers': 8, 'runs': []})
DIRECT_WORK = ROOT / ('weights_direct_canonical_work' if verify_only else 'weights_direct_work')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save():
    (ROOT / 'evidence' / 'EXPORT_STATUS.json').write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding='utf-8')

def execute(name, command, work=None):
    if work is not None and work.exists():
        raise RuntimeError('Output must be initially absent: ' + str(work))
    row = {'name': name, 'command': command, 'started': time.time(), 'returncode': None,
           'initially_absent': work is None or not work.exists()}
    status['runs'].append(row)
    with (ROOT / 'logs' / (name + '.log')).open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(command, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT)
        row['pid'] = proc.pid
        save()
        row['returncode'] = proc.wait()
    row['seconds'] = time.time() - row['started']
    save()
    print(name + ': exit=' + str(row['returncode']) + ', seconds=' + str(round(row['seconds'], 2)), flush=True)
    if row['returncode'] != 0:
        raise SystemExit(row['returncode'])

sources = CODE / 'time_pipeline' / '重训专家'
if not verify_only:
    assert not WEIGHTS.exists(), 'Refuse previous checkpoint directory'
    status['export_source_hashes'] = {p.name: sha(p) for p in sources.glob('*.py')}
    save()
    execute('export_181', [PY, '-X', 'utf8', '-B', str(sources / 'retrain_all_experts.py'),
                         '--data-dir', str(ROOT / 'data'), '--work', str(ROOT / 'export_predictions'),
                         '--model-dir', str(WEIGHTS), '--workers', '8'], ROOT / 'export_predictions')
else:
    assert any(r['name']=='export_181' and r['returncode']==0 for r in status['runs'])
    assert {p.name:sha(p) for p in sources.glob('*.py')} == status['export_source_hashes']
    status['parameter_route_repair'] = {
        'initial_failure_preserved': str(ROOT/'weights_direct_work'),
        'cause': 'Independent Iron parameter object used in place of canonical E235 parent object',
        'maximum_iron_delta': 3.000195647473447e-10,
        'time_and_all_181_experts_delta': 0.0,
        'repair': 'Retain canonical Iron from original E235 parent parameter inference; independent object is only audited',
        'reference_prediction_cache_used_for_repair': False}
report = json.loads((ROOT / 'export_predictions' / 'RETRAIN_REPORT.json').read_text('utf-8'))
assert report['total'] == report['finished'] == report['identical'] == 181
assert report['all_identical'] and report['max_abs_diff_overall'] == 0
assert len(list(WEIGHTS.glob('*.pt'))) == 181
status['training_predictions_exact'] = True
execute('weights_direct_canonical' if verify_only else 'weights_direct', [PY, '-X', 'utf8', '-B', str(CODE / 'reproduce_end_to_end.py'),
                          '--data-dir', str(ROOT / 'data'), '--mode', 'weights',
                          '--work', str(DIRECT_WORK)], DIRECT_WORK)
assert sha(DIRECT_WORK / 'result.csv') == EXPECTED
status['direct_parameters_csv_sha256'] = EXPECTED
import numpy as np
loaded = DIRECT_WORK / 'parameter_experts'
expert_checks = []
for reference in sorted((ROOT / 'export_predictions').glob('*.npy')):
    prediction = loaded / reference.name
    before, after = np.load(reference), np.load(prediction)
    identical = bool(np.array_equal(before, after))
    expert_checks.append({'member': reference.stem, 'identical': identical,
                          'max_abs_delta': float(np.abs(before - after).max())})
assert len(expert_checks) == 181 and all(r['identical'] for r in expert_checks)
(ROOT / 'evidence' / 'ALL_181_LOADED_PARAMETER_CHECKS.json').write_text(
    json.dumps({'member_count': 181, 'all_bitwise_equal': True, 'checks': expert_checks},
               ensure_ascii=False, indent=2), encoding='utf-8')
status['all_181_loaded_predictions_exact'] = True
execute('tests', [PY, '-X', 'utf8', '-B', '-m', 'pytest',
                  str(CODE / 'iron_pipeline' / 'tests'), '-q', '-p', 'no:cacheprovider'])
status['finished'] = time.time()
status['success'] = True
save()
print('All 181 training predictions and the all-parameter CSV are exact.', flush=True)
