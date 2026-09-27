"""Archive closed research records with per-file SHA verification; never train."""
from pathlib import Path
import datetime
import hashlib
import json
import zipfile

N = Path(__file__).resolve().parents[1]
ROOT = N.parents[1]
OUTPUT = Path('C:/Users/huani/Downloads/高炉夜间研究完整记录_20260927.zip')
def digest(data):
    return hashlib.sha256(data).hexdigest()

def main():
    state = json.loads((N/'runs/night_01/STATE.json').read_text(encoding='utf-8'))
    closeout = json.loads((N/'analysis/CLOSEOUT.json').read_text(encoding='utf-8'))
    assert state['stage'] == 'stopped' and not state['active'] and state['queued'] == 0
    assert closeout['automation_status'] == 'PAUSED'
    assert not OUTPUT.exists(), 'Preserve existing archive; do not overwrite'
    files = set()
    for p in N.rglob('*'):
        if p.is_file() and not {'__pycache__', '.pytest_cache'} & set(p.parts):
            if p.name != 'ARCHIVE_VERIFICATION.json':
                files.add(p)
    for directory in ('work/massdream_rrsi_v2_20260926', 'work/v20y_final_20260926'):
        files.update((ROOT/directory).glob('*.py'))
    for name in ('train_samples.csv', 'train_features.csv', 'test_samples.csv', 'test_features.csv'):
        files.add(ROOT/'work/v20y_final_20260926/data'/name)
    old = ROOT/'work/massdream_rrsi_v2_20260926/submissions/MDV2_TimeResidual_20260926'
    files.update(p for p in old.rglob('*') if p.is_file())
    files.add(ROOT/'CURRENT_BEST.json')
    for name in ('requirements.txt', 'pyproject.toml'):
        if (ROOT/name).is_file():
            files.add(ROOT/name)
    records = []
    with zipfile.ZipFile(OUTPUT, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(files):
            arcname = p.relative_to(ROOT).as_posix()
            data = p.read_bytes()
            records.append(dict(path=arcname, size=len(data), sha256=digest(data)))
            z.writestr(arcname, data)
        manifest = dict(created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        files=records, exclusions=['Python caches', 'archive verification sidecar generated after ZIP'],
                        model_weights_saved=False, original_absolute_paths_retained_in_records=True)
        z.writestr('ARCHIVE_MANIFEST.json', json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'))
    with zipfile.ZipFile(OUTPUT) as z:
        assert len(z.namelist()) == len(records)+1 and len(set(z.namelist())) == len(z.namelist())
        assert z.testzip() is None
        for record in records:
            data = z.read(record['path'])
            assert len(data) == record['size'] and digest(data) == record['sha256'], record['path']
    report = dict(verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), path=str(OUTPUT),
                  zip_sha256=digest(OUTPUT.read_bytes()), bytes=OUTPUT.stat().st_size,
                  recorded_files=len(records), uncompressed_bytes=sum(r['size'] for r in records),
                  all_file_sha256_verified=True, zip_crc_verified=True, model_weights_saved=False)
    (N/'analysis/ARCHIVE_VERIFICATION.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    OUTPUT.with_suffix('.zip.sha256').write_text(report['zip_sha256']+'  '+OUTPUT.name+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
