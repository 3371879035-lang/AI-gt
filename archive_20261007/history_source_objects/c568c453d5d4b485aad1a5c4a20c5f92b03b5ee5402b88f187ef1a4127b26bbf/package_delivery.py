"""Package full evidence including Git-ignored predictions and source versions."""
from pathlib import Path
import json,hashlib,zipfile,sys
HERE=Path(__file__).resolve().parents[1];REPO=HERE.parents[1]
sys.path.insert(0,str(HERE))
from run import sha,write

def package(destination):
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    files=set()
    for root in (HERE,REPO/'work/v20y_final_20260926'):
        for p in root.rglob('*'):
            if not p.is_file():continue
            if p.name=='DELIVERY.json':continue
            if any(x in p.parts for x in ('__pycache__','.pytest_cache','delivery')):continue
            if p.suffix in ('.zip','.log','.partial'):continue
            files.add(p)
    for name in ('CURRENT_BEST.json','SUBMISSION_LEDGER.csv','COMPETITION_STATE.md'):
        files.add(REPO/name)
    for pattern in ('*/*STATUS.json','*/REPORT.md'):
        files.update((REPO/'work').glob(pattern))
    inventory={str(p.relative_to(REPO)).replace('\\','/'):sha(p) for p in sorted(files)}
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(files):z.write(p,str(p.relative_to(REPO)).replace('\\','/'))
        z.writestr('PACKAGE_MANIFEST.json',json.dumps({'sha256':inventory,'files':len(inventory)},indent=2))
    with zipfile.ZipFile(destination) as z:
        assert z.testzip() is None
        for name,digest in inventory.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==digest
    result={'path':str(destination),'bytes':destination.stat().st_size,'sha256':sha(destination),
            'payload_files':len(inventory),'crc_and_member_hashes_verified':True,
            'scope':'source, proposals, complete populations/replays/predictions, baseline models, frozen V20Y sources/data/model and historical status reports',
            'not_a_competition_submission':True}
    write(HERE/'DELIVERY.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':package(sys.argv[1])
