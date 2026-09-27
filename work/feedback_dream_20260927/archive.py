"""Save full local research evidence; Git contains the smaller reviewable subset."""
import hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import controller as c


def main():
    output=Path.home()/'Downloads/高炉反馈闭环与防过拟合研究_20260927.zip'
    if output.exists():raise FileExistsError(output)
    roots=[c.HERE]+[c.WORK/name for name in ('structural_dream_20260927_r07_crossfit',
        'structural_dream_20260927_r08_honest','structural_dream_20260927_r09_verify','structural_dream_20260927_r09_confirm')]
    roots += [c.WORK/'structural_dream_20260927_r05/runs'/name for name in ('crossfit_feedback_r07','honest_feedback_r08','verify_feedback_r09')]
    files=[c.WORK.parent/'README.md',c.WORK.parent/'CURRENT_BEST.json']
    for root in roots:
        files += [p for p in root.rglob('*') if p.is_file() and p.name!='ARCHIVE_RECEIPT.json'
                  and not {'__pycache__','.pytest_cache'}.intersection(p.parts) and p.suffix!='.pyc']
    manifest={}
    with ZipFile(output,'x',ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(set(files)):
            name=p.relative_to(c.WORK.parent).as_posix();data=p.read_bytes()
            manifest[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest());z.writestr(name,data)
        import json
        z.writestr('ARCHIVE_MANIFEST.json',json.dumps(dict(created_at=c.now(),files=manifest,
            purpose='Research evidence, NOT a contest submission',
            dependencies='Original competition data and historical repository/cache artifacts remain required.'),ensure_ascii=False,indent=2))
    with ZipFile(output) as z:
        assert z.testzip() is None and len(z.namelist())==len(manifest)+1
        for name,entry in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==entry['sha256']==c.sha(c.WORK.parent/name)
    receipt=dict(path=str(output),source_files=len(manifest),bytes=output.stat().st_size,sha256=c.sha(output),
                 crc_and_all_member_hashes_verified=True,competition_submission=False)
    c.write(c.HERE/'ARCHIVE_RECEIPT.json',receipt);print(receipt)


if __name__=='__main__':main()
