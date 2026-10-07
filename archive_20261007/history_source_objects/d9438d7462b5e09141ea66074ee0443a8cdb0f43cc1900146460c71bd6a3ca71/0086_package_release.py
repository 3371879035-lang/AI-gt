"""Build a self-contained code/model archive after successful numeric verification."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,zipfile
ROOT=Path(__file__).resolve().parent
NAME='V20Y_96_4786_Code_Model.zip'

def main(model_dir,ci=False):
    source=Path(model_dir).resolve();target=ROOT/'models'
    report=ROOT/'audit'/('CI_NUMERIC_VERIFICATION.json' if ci else 'NUMERIC_VERIFICATION.json')
    result=json.loads(report.read_text())
    if not result['passed'] or result['rows']!=322 or result['max_abs_difference']>1e-8:raise ValueError('verification required')
    if source!=target.resolve():
        if target.exists():raise FileExistsError('Canonical models already exist; do not overwrite frozen release')
        shutil.copytree(source,target)
    files=[]
    for p in ROOT.rglob('*'):
        if not p.is_file():continue
        rel=p.relative_to(ROOT)
        if any(x in ['.git','__pycache__','.pytest_cache','models_ci','models_retrained','reproduced','reproduced_ci'] for x in rel.parts):continue
        if p.name in [NAME,'RELEASE_MANIFEST.json','TRAIN_PID','CI_READY.txt']:continue
        files.append(p)
    manifest={str(p.relative_to(ROOT)):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)}
    (ROOT/'RELEASE_MANIFEST.json').write_text(json.dumps({'files':manifest,'numeric_verification':result,'ci':ci,'github_run_id':os.environ.get('GITHUB_RUN_ID')},indent=2)+'\n')
    files.append(ROOT/'RELEASE_MANIFEST.json')
    with zipfile.ZipFile(ROOT/NAME,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(files):z.write(p,arcname='V20Y_96_4786_Code_Model/'+str(p.relative_to(ROOT)))
    with zipfile.ZipFile(ROOT/NAME) as z:
        if z.testzip() is not None:raise ValueError('ZIP CRC failed')
    print(json.dumps({'path':str(ROOT/NAME),'bytes':(ROOT/NAME).stat().st_size,'sha256':hashlib.sha256((ROOT/NAME).read_bytes()).hexdigest(),'members':len(files)},indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--model-dir',type=Path,default=ROOT/'models');ap.add_argument('--ci',action='store_true');a=ap.parse_args();main(a.model_dir,a.ci)
