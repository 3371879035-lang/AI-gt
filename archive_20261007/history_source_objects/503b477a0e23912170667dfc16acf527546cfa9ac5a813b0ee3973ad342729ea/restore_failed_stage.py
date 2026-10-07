from pathlib import Path
import json,zipfile,hashlib
BASE=Path(r'D:\AI+钢铁5\材料精简_20261007')
s=json.loads((BASE/'ACTIVE_SLIM_RUN.json').read_text(encoding='utf-8'));r=Path(s['package']).resolve()
extras=[f for f in r.rglob('*') if f.is_file() and f.relative_to(r).as_posix() not in s['original_files']]
assert [f.relative_to(r).as_posix() for f in extras]==['AIC-2026-53177580-代码工程/validate/verify_compact_parent_metadata.py']
for f in extras:
    assert f.resolve().is_relative_to(r);f.unlink()
with zipfile.ZipFile(s['backup_zip']) as z:
    for i in z.infolist():
        if i.is_dir():continue
        rel='/'.join(Path(i.filename).parts[1:]);f=(r/rel).resolve();assert f.is_relative_to(r)
        f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(z.read(i))
assert {f.relative_to(r).as_posix():{'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'size':f.stat().st_size} for f in r.rglob('*') if f.is_file()}==s['original_files']
print('Isolated staging copy restored. Original submission unchanged.')

