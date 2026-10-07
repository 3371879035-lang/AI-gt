"""Publish only after archive and independent cache-free inference gates pass."""
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
FORMAL = Path(r'D:\AI+钢铁5\复赛提交文档')
TEAM = 'AIC-2026-53177580-求放过-复赛-张一涵'
STAGE = ROOT/'staging'/TEAM
BEFORE_ZIP = 'dcbd72c55be67825a8696df3d1bb39a8b72334e5d70a2c5913661eb00a3bdcb3'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def tree(path):
    return {p.relative_to(path).as_posix(): sha(p) for p in path.rglob('*') if p.is_file()}

before = json.loads((ROOT/'evidence'/'BEFORE_MANIFEST.json').read_text('utf-8'))
after = json.loads((ROOT/'evidence'/'FINAL_DELIVERY_MANIFEST.json').read_text('utf-8'))
receipt = json.loads((ROOT/'evidence'/'VERIFIED_ARCHIVES.json').read_text('utf-8'))
# The independent archive check must have been executed, not only prepared.
independent = json.loads((ROOT/'evidence'/'independent_final_delivery_review.json').read_text('utf-8'))
assert independent['passed'] and independent['fresh_parameter_inference_passed']
assert independent['reference_prediction_caches_absent'] and independent['training_tables_absent']
assert independent['csv_sha256'] == receipt['csv_sha256']
assert tree(FORMAL/TEAM) == before
assert tree(STAGE) == after
assert sha(FORMAL/receipt['archives'][0]['file']) == BEFORE_ZIP
for entry in receipt['archives']:
    assert sha(ROOT/entry['file']) == entry['sha256']
    assert (ROOT/entry['file']).stat().st_size == entry['bytes']

temp = FORMAL/(TEAM+'_补齐待发布')
old = ROOT/'backup'/'补齐前作品目录'
assert not temp.exists() and not old.exists()
# Explicit resolved path bounds before moving anything on Windows.
assert temp.resolve().parent == FORMAL.resolve()
assert (FORMAL/TEAM).resolve().parent == FORMAL.resolve()
assert old.resolve().parent == (ROOT/'backup').resolve()
shutil.copytree(STAGE,temp)
assert tree(temp) == after
(FORMAL/TEAM).rename(old)
temp.rename(FORMAL/TEAM)
for entry in receipt['archives']:
    destination = FORMAL/entry['file']
    if destination.exists():
        shutil.copy2(destination,ROOT/'backup'/entry['file'])
    pending = destination.with_name(destination.name+'.pending')
    assert not pending.exists()
    shutil.copy2(ROOT/entry['file'],pending)
    assert sha(pending) == entry['sha256']
    os.replace(pending,destination)
    assert sha(destination) == entry['sha256']
assert tree(FORMAL/TEAM) == after
published = {**receipt,'published_folder':str(FORMAL/TEAM),
             'published_archives':[str(FORMAL/e['file']) for e in receipt['archives']],
             'previous_version_preserved':str(old),'independent_review_passed':True}
(ROOT/'evidence'/'PUBLISHED_RECEIPT.json').write_text(json.dumps(published,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps({'published_folder':published['published_folder'],
                  'published_archives':published['published_archives'],
                  'csv_sha256':published['csv_sha256'],'main_files':published['main_files'],
                  'parameter_files':published['total_parameter_or_preprocessor_files']},ensure_ascii=False,indent=2))
