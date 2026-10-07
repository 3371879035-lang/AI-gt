"""Bind actual X-only result and compact evidence after root source review."""
import datetime, hashlib, json, pathlib
ROOT = pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
STORE = ROOT / 'model_execution'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text('utf-8-sig'))
def write(p, d): p.write_text(json.dumps(d, indent=2, ensure_ascii=True) + '\n', 'utf-8')
r = read(STORE / 'REAL64_X_ENGINEERING_REPORT.json')
gate = read(STORE / 'ROOT_64X_ENGINEERING_REVIEW.json')
if r['status'] != 'REAL64_X_ONLY_D1_STREAM_ENGINEERING_PASS_NOT_LEARNING': raise ValueError('no valid real engineering')
if r['actual_targets_loaded'] or r['actual_BODY_updated']: raise ValueError('out of X-only scope')
if r['source_files'] != gate['source_files'] or r['root_review_sha256'] != sha(STORE / 'ROOT_64X_ENGINEERING_REVIEW.json'): raise ValueError('source root binding drift')
for name, digest in r['source_files'].items():
    if sha(pathlib.Path(gate['snapshot_path']) / name) != digest: raise ValueError('snapshot drift')
for e in r['teacher_artifacts']:
    if sha(pathlib.Path(e['checkpoint_path'])) != e['checkpoint_sha256'] or sha(pathlib.Path(e['source_path'])) != e['source_sha256']:
        raise ValueError('teacher integrity drift')
if len(r['teacher_artifacts']) != 57: raise ValueError('complete 57 actual teacher scope')
if sha(ROOT / 'data' / 'dataset.npz') != 'bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841': raise ValueError('owned official dataset drift')
if not all(c['converged'] and c['stationarity_linf'] <= 1e-10 and c['adjoint_residual_linf'] < 1e-10 for c in r['adjoint_certificates']): raise ValueError('actual numerical certificate')
if not all(p['bitwise_equal'] for k,p in r['parity'].items() if k in ('anchor', 'physical_HEAD_JVP')): raise ValueError('actual physical parity')
compact = {k:v for k,v in r.items() if k not in ('fit_row_indices', 'teacher_artifacts')}
compact['actual_teacher_count'] = 57
compact['memory_evidence'] = 'Available memory measured at start/end only; no peak-memory claim.'
compact['actual_report_sha256'] = sha(STORE / 'REAL64_X_ENGINEERING_REPORT.json')
write(STORE / 'REAL64_COMPACT.json', compact)
review = dict(status='ROOT_REVIEWED_REAL64_X_ONLY_PASS_READY_FOR_SEPARATELY_REVIEWED_ACTUAL_WORKER',
    time=datetime.datetime.now(datetime.timezone.utc).isoformat(), actual_report_sha256=compact['actual_report_sha256'],
    compact_report_sha256=sha(STORE / 'REAL64_COMPACT.json'), source_files=r['source_files'], teacher_paths_validated=114,
    scientific_training_started=False, scientific_benefit_established=False, formal_dispatch_authorized=False,
    conclusion='Actual complete teacher graph and full mixed gradient work within measured available RAM. Next actual fixed-protocol worker needs its own source/target-boundary/cold-load gate.',
    memory_peak_measured=False, other_AI_untouched=True)
write(ROOT / 'reviews' / 'D1_REAL64_ROOT_REVIEW.json', review)
write(STORE / 'ENGINEERING_REPORT.json', review)
s = read(ROOT / 'CURRENT_STATE.json')
s['status'] = 'ACTIVE_D1_REAL64_PASSED_ACTUAL_WORKER_IMPLEMENTATION'
s['D1'].update(real64_X_only_pass=True, actual64_seconds=r['seconds'], real_teacher_training_started=False,
    streaming_and_actual_binding_pending=False, actual_label_worker_pending=True)
write(ROOT / 'CURRENT_STATE.json', s)
print(json.dumps({k:review[k] for k in ('status','teacher_paths_validated','scientific_training_started')}))
