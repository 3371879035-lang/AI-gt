"""Root-reviewed one-shot X-only engineering launcher; no teacher fits."""
import datetime, hashlib, json, pathlib, shutil, subprocess
import psutil

ROOT = pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
STORE = ROOT / 'model_execution'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value): path.write_text(json.dumps(value, indent=2, ensure_ascii=True) + '\n', encoding='utf-8')

ready = json.loads((STORE / 'BENCHMARK_SOURCE_READY.json').read_text('utf-8-sig'))
for name, digest in ready['source_files'].items():
    if pathlib.Path(name).name != name or sha(STORE / name) != digest:
        raise ValueError('immutable reviewed source mismatch: ' + name)
report = json.loads((STORE / 'SYNTHETIC_REPORT.json').read_text('utf-8-sig'))
if sha(STORE / 'SYNTHETIC_REPORT.json') != ready['synthetic_stream_report_sha256']:
    raise ValueError('synthetic report mismatch')
if report['physical_graph']['member_streamed_vs_full_implicit_max_error'] >= 1e-10:
    raise ValueError('stream equivalence not established')
record_path = STORE / 'REAL64_PROCESS.json'
if record_path.exists():
    record = json.loads(record_path.read_text('utf-8-sig'))
    try:
        p = psutil.Process(record['pid'])
        if abs(p.create_time() - record['create_time']) < .01 and p.exe().lower() == record['exe'].lower() and p.cmdline() == record['cmdline']:
            raise RuntimeError('actual64 process already running')
    except psutil.NoSuchProcess:
        pass
    if (STORE / 'REAL64_X_ENGINEERING_REPORT.json').exists():
        raise RuntimeError('actual64 already completed; no duplicate launch')
frozen_id = hashlib.sha256(json.dumps(ready['source_files'], sort_keys=True).encode()).hexdigest()
snapshot = STORE / 'engineering64_snapshot' / frozen_id
snapshot.mkdir(parents=True, exist_ok=True)
for name, digest in ready['source_files'].items():
    dest = snapshot / name
    if dest.exists() and sha(dest) != digest: raise ValueError('existing snapshot drift')
    if not dest.exists(): shutil.copyfile(STORE / name, dest)
    if sha(dest) != digest: raise ValueError('copied snapshot mismatch')
gate = dict(status='APPROVED_REAL64_X_ONLY_D1_ENGINEERING', time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_files=ready['source_files'], snapshot_path=str(snapshot), snapshot_id=frozen_id,
    source_review='Root read actual physical anchor, whitelisted BODY, exact mixed VJP, member-stream equivalence and explicit read-only teacher loader.',
    synthetic_report_sha256=ready['synthetic_stream_report_sha256'], actual_targets_permitted=False,
    body_updates_permitted=False, training_benefit_established=False, official_feedback_used=False)
write(STORE / 'ROOT_64X_ENGINEERING_REVIEW.json', gate)
protocol = json.loads((ROOT / 'model_dream' / 'MODEL_D1_ACTUAL_FIXED_PROTOCOL.json').read_text('utf-8-sig'))
write(ROOT / 'reviews' / 'D1_SYNTHETIC_EXTENSION_BINDING.json', dict(original_protocol_synthetic_sha256=protocol['synthetic_binding']['sha256'],
    current_extended_synthetic_sha256=ready['synthetic_stream_report_sha256'], protocol_unchanged=True,
    explanation='Synthetic report was extended with exact streamed-versus-full derivative tests after model fixed its scientific protocol. No actual D1 labels or scores were observed for this extension.',
    original_report_bytes_preserved=False, no_claim_of_original_byte_reconstruction=True))
cmd = [r'D:\python\python.exe', '-X', 'utf8', '-B', str(snapshot / 'engineering64.py')]
log = open(STORE / 'REAL64_PROCESS.log', 'ab', buffering=0)
p = subprocess.Popen(cmd, cwd=snapshot, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
identity = psutil.Process(p.pid)
record = dict(pid=p.pid, create_time=identity.create_time(), exe=identity.exe(), cmdline=identity.cmdline(),
    snapshot_path=str(snapshot), source_id=frozen_id, started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    phase='REAL_MODEL_X_ONLY_ENGINEERING', actual_label_training=False, actual_targets_loaded=False, threads=1)
write(record_path, record)
write(STORE / 'ENGINEERING_REPORT.json', dict(status='REAL64_X_ONLY_RUNNING', process=record,
    scientific_training_started=False, benefit_established=False))
print(json.dumps(record, ensure_ascii=True))
