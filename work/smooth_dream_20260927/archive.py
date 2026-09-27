"""Full ignored run evidence plus source snapshots; not a contest ZIP."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile,ZIP_DEFLATED
import review

c=review.c;WORK=review.WORK;HERE=review.HERE

def main():
    output=Path.home()/'Downloads/高炉联合平滑函数研究_20260927.zip'
    if output.exists():raise FileExistsError(output)
    names=['smooth_dream_20260927','structural_dream_20260927_r10_smooth',
           'structural_dream_20260927_r10b_smooth','structural_dream_20260927_r11_logsmooth']
    roots=[WORK/n for n in names]+[WORK/'structural_dream_20260927_r05/runs'/n for n in
        ('smooth_feedback_r10','smooth_repair_r10b','logsmooth_feedback_r11')]
    files=[WORK.parent/'README.md',WORK.parent/'CURRENT_BEST.json']
    for root in roots:
        files.extend(p for p in root.rglob('*') if p.is_file() and p.name!='ARCHIVE_RECEIPT.json'
            and not {'__pycache__','.pytest_cache'}.intersection(p.parts) and p.suffix!='.pyc')
    manifest={}
    with ZipFile(output,'x',ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(set(files)):
            name=p.relative_to(WORK.parent).as_posix();data=p.read_bytes()
            manifest[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest());z.writestr(name,data)
        z.writestr('ARCHIVE_MANIFEST.json',json.dumps(dict(created_at=c.now(),files=manifest,
            purpose='Research evidence, NOT a contest submission',
            dependencies='Original repository, official training data and historical prediction caches remain necessary.'),indent=2))
    with ZipFile(output) as z:
        assert z.testzip() is None and len(z.namelist())==len(manifest)+1
        for name,m in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==m['sha256']==c.sha(WORK.parent/name)
    receipt=dict(path=str(output),source_files=len(manifest),bytes=output.stat().st_size,sha256=c.sha(output),
        crc_and_member_source_hashes_verified=True,competition_submission=False)
    c.write(HERE/'ARCHIVE_RECEIPT.json',receipt);print(json.dumps(receipt,ensure_ascii=False))

if __name__=='__main__':main()
