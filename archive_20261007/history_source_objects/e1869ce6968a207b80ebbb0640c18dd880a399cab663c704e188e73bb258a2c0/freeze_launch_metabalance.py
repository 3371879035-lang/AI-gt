"""Freeze one independently reviewed finite MetaBalance pair, then preflight once."""
from pathlib import Path
import datetime, hashlib, importlib.util, json, shutil, subprocess, sys
import psutil

R = Path(__file__).resolve().parents[1]
P = R / 'model_dream/after_companion_replication_feedback'
F = R / 'model_dream/frozen_metabalance_baf3cf927ab2'
H = F / 'runtime_v2'
receipt = R / 'runtime/metabalance_ACTUAL_PROCESS.json'
EXPECTED_HELPER = 'baf3cf927ab269d0d9d4d3cfdc8258f43efde143ebfd6dcaa0d9e2c1b639a867'

def read(p): return json.loads(p.read_text('utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p, v): p.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + '\n', 'utf-8')
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()

if F.exists() or receipt.exists():
    raise RuntimeError('Existing frozen/start evidence; no duplicate fit launch')
peers = ['reviews/METABALANCE_INDEPENDENT_SOURCE_REVIEW.json', 'reviews/METABALANCE_RUNTIME_INDEPENDENT_REVIEW.json']
for name in peers:
    report = read(R / name)
    assert report['sourceapproved'] is True and not report['blockers'], name
assert sha(P / 'runtime_v2/run.py') == EXPECTED_HELPER
assert sha(P / 'MANIFEST.json') == '1a7bc4339414afdaab6b579921c09645fb0b01f84a44b7253c365562024caca0'
assert sha(P / 'runtime_v2/MANIFEST.json') == '4ad9b200e93b8a6fda83808e92aa9de47a7d2ef7a81c30d207ac583ab91c551b'
files = {**read(P / 'MANIFEST.json')['files'], **{'runtime_v2/' + n: h for n, h in read(P / 'runtime_v2/MANIFEST.json')['files'].items()}}
for name, digest in files.items():
    assert sha(P / name) == digest, name
for name in ('MANIFEST.json', 'runtime_v2/MANIFEST.json'):
    files[name] = sha(P / name)
runtime_peer = read(R / peers[1])
for name, digest in runtime_peer['source_sha256'].items():
    assert sha(P / name) == digest, 'Peer source drift ' + name

auditrel = 'model_dream/frozen_companion_fixed26_767640b47ce4/actual_engineering/DEV1_PARENT_BOUNDARY_AUDIT.json'
audit = read(R / auditrel)
assert audit['status'] == 'ROOT_METADATA_BOUNDARY_VERIFIED' and not audit['failed']
assert audit['check_count'] == len(audit['all_checks']) == 4680 and all(c['pass'] is True for c in audit['all_checks'])
assert audit['auditor_sha256'] == sha(P / 'runtime_v2/audit_dev1_parent.py')
inputs = ['data/dataset.npz', 'data/protocol.json', 'data/parents_w07/dev1/predictions.npz', 'data/parents_w07/dev1/metadata.json', 'worker_template.py', 'service_objective/teacher_adapter.py']
input_bindings = {n: sha(R / n) for n in inputs}
assert audit['metadata_sha256'] == input_bindings['data/parents_w07/dev1/metadata.json']
gen = read(P / 'runtime_v2/GENERATED_REPORT.json')
persist = read(P / 'runtime_v2/PERSISTENCE_CONTRACT_REPORT.json')
assert gen.get('actual_fit_calls', 0) == persist.get('actual_fit_calls', 0) == 0

# No existing owned Iron launcher/fit/cold process may overlap this finalizer.
iron_receipt = read(R / 'runtime/iron_lattice_ACTUAL_PROCESS.json')
try:
    q = psutil.Process(iron_receipt['pid'])
    if abs(q.create_time() - iron_receipt['create_time']) < 1e-5 and q.cmdline() == iron_receipt['cmdline']:
        raise RuntimeError('Iron finite pair still alive; defer without duplicate fit')
except psutil.NoSuchProcess:
    pass
iron_report = read(R / 'model_dream/frozen_iron_lattice_5375cf9802dc/actual_engineering/PAIR_REPORT.json')
assert iron_report['status'] == 'COMPLETE_PAIRED_INTERNAL_ENGINEERING', iron_report['status']

F.mkdir()
for name in files:
    dest = F / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(P / name, dest)
science_names = ['source.py', 'main.py', 'adapter/main.py', 'gradient_rule.py', 'gradient_torch.py', 'PROTOCOL.json', 'GENERATED_REPORT.json']
science_gate = dict(status='ROOT_APPROVED_BOUNDED_ACTUAL_PAIR', time=now(), root_source_review_approved=True,
    source_bindings={n: sha(F / n) for n in science_names}, manifest_sha256=sha(F / 'MANIFEST.json'),
    scientific_peer_sha256=sha(R / peers[0]), outer_labels_authorized=False, automatic_fit_retry=False,
    scope='Root read actual gradient source/rule/backend/protocol/generated tests/history and exact final runtime persistence diff; one reused dev1 fixed26 pair only')
put(F / 'ROOT_GATE.json', science_gate)
gate = dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING', time=now(), helper_sha256=sha(H / 'run.py'),
    source_files={n: sha(F / n) for n in files}, input_bindings=input_bindings,
    audit_bindings={n: sha(R / n) for n in [auditrel, *peers]}, dev1_audit_relative_path=auditrel,
    parent_recipe_hash=audit['parent_recipe_hash'], worker_budget_gib=1.4, native_threads=1,
    preimport_minimum_gib=5.9, runtime_reserve_gib=5, total_logical_core_cap=20,
    arms=['raw_shared', 'metabalance_shared'], fixed_epochs=26, pair_optimizer_updates=1040,
    pair_training_vjps=2080, pair_extra_diagnostic_vjps=0, outer_labels_authorized=False,
    automatic_fit_retry=False, science_gate_sha256=sha(F / 'ROOT_GATE.json'),
    root_verified_fit_parent_row_excluded=True, root_verified_query_parent_excluded=True,
    limits=['Dev1 reused, fixed clock chosen on exposed dev0, no independent holdout',
        'Unknown backward path retains 1.4GiB resource profile; no inherited .7 claim',
        'All own fits exit before eight serial fresh cold states; mutex is this pair scope',
        'Two training VJPs per optimizer update; diagnostics reuse them, zero extra VJP',
        'Returned state persisted before budget/epoch0 qualification, first failure preserved',
        'No outer target scoring, no official reward, no submission candidate assumed'])
put(H / 'ROOT_GATE.json', gate)
# Standard-library helper preflight BEFORE starting any actual subprocess.
sys.path.insert(0, str(H))
spec = importlib.util.spec_from_file_location('metabalance_frozen_root_preflight', H / 'run.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.gate()
put(R / 'reviews/METABALANCE_ROOT_FREEZE_REVIEW.json', dict(status='ROOT_AND_PEER_REVIEWED_FROZEN_PREFLIGHT_PASS', time=now(),
    source_files=gate['source_files'], scientific_gate_sha256=sha(F / 'ROOT_GATE.json'), runtime_gate_sha256=sha(H / 'ROOT_GATE.json'),
    source_peer_sha256=sha(R / peers[0]), runtime_peer_sha256=sha(R / peers[1]),
    actual_fit_calls=0, parent_boundary_checks=4680, budget=dict(fits=4, updates=1040, training_vjps=2080, extra_vjps=0), limits=gate['limits']))
free = psutil.virtual_memory().available / 2**30
busy = psutil.cpu_percent(interval=.5) / 100 * psutil.cpu_count()
if free < 6.4 or busy + 1 > 20:
    put(R / 'reviews/METABALANCE_LAUNCH_DEFERRED.json', dict(status='FROZEN_PREFLIGHT_PASS_RESOURCE_DEFERRED_NO_START', time=now(), free_gib=free, used_cores=busy))
    print('FROZEN_PREFLIGHT_PASS_RESOURCE_DEFERRED_NO_START')
    sys.exit(0)
cmd = [str(Path(sys.executable).resolve()), '-X', 'utf8', '-B', str(H / 'run.py'), '--pair']
with (H / 'PAIR_LAUNCH.log').open('x', encoding='utf-8') as log:
    child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), cwd=R)
    q = psutil.Process(child.pid)
    v = dict(status='LAUNCHED_ONE_META_BALANCE_FINITE_INTERNAL_PAIR', time=now(), pid=q.pid, create_time=q.create_time(),
        exe=q.exe(), cmdline=q.cmdline(), argv=cmd, output_directory=str(H), helper_sha256=sha(H / 'run.py'),
        source_sha256=sha(F / 'main.py'), scientific_gate_sha256=sha(F / 'ROOT_GATE.json'), runtime_gate_sha256=sha(H / 'ROOT_GATE.json'),
        prelaunch_available_gib=free, prelaunch_used_cores=busy, outer_scored=False, automatic_fit_retry=False, new_official_gain=False)
    with receipt.open('x', encoding='utf-8') as out: json.dump(v, out, ensure_ascii=False, indent=2)
print(json.dumps(v, ensure_ascii=False))
