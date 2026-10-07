"""Publish only the verified archive and directory, retaining previous material intact."""
from pathlib import Path
import hashlib, json, os, shutil, time

ROOT=Path(__file__).resolve().parent
BASE=Path(r'D:\AI+钢铁5').resolve()
FORMAL=BASE/'复赛提交文档'
NAME='AIC-2026-53177580-求放过-复赛-张一涵'
ZIP_NAME='AIC-2026-53177580-求放过-复赛-作品材料.zip'
SOURCE=FORMAL/NAME
STAGE=ROOT/'staging'/NAME
BACKUP=ROOT/'backup'/'正式目录_模板调整前'
DEST_ZIP=FORMAL/ZIP_NAME
TEMP_ZIP=FORMAL/(ZIP_NAME+'.verified.tmp')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def manifest(p): return {x.relative_to(p).as_posix():sha(x) for x in Path(p).rglob('*') if x.is_file()}
receipt=json.loads((ROOT/'evidence/FINAL_TEMPLATE_PACKAGE_RECEIPT.json').read_text('utf-8'))
expected=json.loads((ROOT/'evidence/final_material_manifest.json').read_text('utf-8'))
before=json.loads((ROOT/'before_manifest.json').read_text('utf-8'))
assert receipt['passed'] and manifest(STAGE)==expected
archive=Path(receipt['candidate_archive'])
assert archive.resolve().parent==ROOT.resolve() and sha(archive)==receipt['archive_sha256']
assert SOURCE.resolve().parent==FORMAL.resolve() and SOURCE.resolve().is_relative_to(BASE)
assert BACKUP.resolve().is_relative_to(ROOT.resolve()) and BACKUP.resolve().is_relative_to(BASE)
assert BACKUP.resolve()!=SOURCE.resolve() and not BACKUP.exists()
assert manifest(SOURCE)==before, 'Published directory was modified by another process'
assert sha(DEST_ZIP)=='3d4ca05bf2d5fa18956eb73ab9aae8d20f1293f793f6c5787fc9a88de6490b81'
assert sha(ROOT/'backup'/ZIP_NAME)==sha(DEST_ZIP)
assert not TEMP_ZIP.exists()
# No recursive removal is used. The entire old directory is retained in the audited backup.
shutil.copyfile(archive,TEMP_ZIP)
assert sha(TEMP_ZIP)==receipt['archive_sha256']
SOURCE.rename(BACKUP)
try:
    shutil.copytree(STAGE,SOURCE)
    assert manifest(SOURCE)==expected
    os.replace(TEMP_ZIP,DEST_ZIP)
    assert sha(DEST_ZIP)==receipt['archive_sha256']
except BaseException:
    if SOURCE.exists():
        failed=ROOT/'backup'/('未发布目录_'+str(time.time_ns()))
        assert failed.resolve().is_relative_to(ROOT.resolve())
        SOURCE.rename(failed)
    BACKUP.rename(SOURCE)
    raise
published={**receipt,'published_zip':str(DEST_ZIP),'published_directory':str(SOURCE),
    'previous_directory_backup':str(BACKUP),'previous_zip_backup':str(ROOT/'backup'/ZIP_NAME),
    'publication_file_manifest_equal':True,'published_zip_sha256':sha(DEST_ZIP),'published_at_unix':time.time()}
(ROOT/'evidence/PUBLISHED_TEMPLATE_PACKAGE_RECEIPT.json').write_text(json.dumps(published,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:published[k] for k in ['passed','published_zip','published_zip_sha256','archive_bytes','published_directory','previous_directory_backup']},ensure_ascii=False,indent=2))
