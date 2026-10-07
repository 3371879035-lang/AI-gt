"""Own-root initialization and read-only provenance capture, zero numerical fit."""
import hashlib
import json
from pathlib import Path
import shutil
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
OLD = Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
AUDIT = Path(r'D:\AI+钢铁\research\cross_project_diagnosis_20261004')
ATTACHMENT = Path(r'C:\Users\huani\.codex\attachments\517d1d2d-1583-4ea4-958b-7fc44104fcd8\已粘贴的文本.txt')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def write(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT): raise ValueError('New root only')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def main():
    inputs = ['data/dataset.npz', 'data/protocol.json']
    for fold in ('dev0', 'dev1'):
        inputs.extend([f'data/parents_w07/{fold}/predictions.npz', f'data/parents_w07/{fold}/metadata.json'])
    copied = []
    for relative in inputs:
        source = OLD/relative
        destination = ROOT/'assets/frozen_inputs'/relative
        digest = sha(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if sha(destination) != digest: raise RuntimeError('Existing input changed: '+relative)
        else: shutil.copy2(source, destination)
        if sha(destination) != digest: raise RuntimeError('Input copy mismatch')
        copied.append(dict(source=str(source), destination=str(destination), sha256=digest,
                           bytes=source.stat().st_size, decoded=False))
    ancestry = []
    for source in [ATTACHMENT, AUDIT/'ROOT_DIAGNOSIS_AND_DIRECTION.txt',
                   AUDIT/'steel1/REPORT.md', AUDIT/'steel2/REPORT.md',
                   OLD/'reviews/EPISODIC_FIXED12_ROOT_ENGINEERING_RESULT_REVIEW.json',
                   OLD/'reviews/OFFICIAL_INPUT_COVERAGE_ROOT_REVIEW.json',
                   OLD/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json',
                   OLD/'reviews/THROUGHPUT_CAUSAL_AUDIT_20261004.json']:
        if not source.is_file(): raise RuntimeError('Missing reported evidence: '+str(source))
        ancestry.append(dict(path=str(source), sha256=sha(source), use='READ_ONLY_REPORTED_EVIDENCE'))
    now = datetime.now(timezone.utc).isoformat()
    write(ROOT/'evidence/INPUT_AND_HISTORY_MANIFEST.json', dict(
        time_utc=now, copied_inputs=copied, historical_sources=ancestry,
        new_fits=0, decoded_targets=0, foreign_files_modified=False,
        warning='Copied stage ancestry is not a new fit, new holdout or independent validation.'))
    settings = dict(root=str(ROOT), input_root=str(ROOT/'assets/frozen_inputs'),
                    previous_root_read_only=str(OLD), compute='CPU_ONLY', total_cpu_cap=22,
                    native_threads_per_worker=1, preimport_min_gib=5.9, runtime_reserve_gib=5,
                    default_unknown_worker_gib=1.4, gpu_connection_ready=False,
                    automatic_fit_retry=False, automatic_contest_upload=False,
                    units={'Iron':'ton','Time':'minute'}, official_scores_archive_only=True,
                    test_version='synthetic_round2_v2_322', dev_partitions_all_previously_used=True)
    if not (ROOT/'SETTINGS.json').exists(): write(ROOT/'SETTINGS.json', settings)
    print(json.dumps({'status':'INPUTS_COPIED_HASH_VERIFIED_NO_FIT', 'copies':len(copied),
                      'evidence_sources':len(ancestry), 'bytes':sum(p['bytes'] for p in copied)}))

if __name__ == '__main__': main()
