"""Restore immutable sources/data and exact archived predictions, not model inference.
Run once in a full repository checkout before standalone training or packaging.
"""
from pathlib import Path
import argparse,base64,csv,gzip,hashlib,io,json,subprocess,zipfile
ROOT=Path(__file__).resolve().parent
PIN='a21e41e6a6006fbc15fb861d6e94e700558ce0d2'
HASHES={
 'core.py':'19acd1efd33e3e1bdefab034ad83b803dab45b28a586aeb84e5a0bc3f988adbf',
 'additive.py':'037d5981399df48cecc0a48bb518c6da3daff90219934051cae7a29ef278bb68',
 'train_samples.csv':'1af35e31acb9aa6069903925f7d5e5f472668e080da962e5608f3f9a69f1f9ba',
 'train_features.csv':'9d8e243379b2be13da9884750d26c0825da9bb57df4aa1e57f3537d0ec9284c6',
 'test_samples.csv':'0f90e5f017d49c50b9e5e5cb333b4c000cfe4173136562f112d159de834540e8',
 'test_features.csv':'45042c24cfe8b94841c0a4b8be8c49f45dedbb1d49dbda53d1dc6492defa6843'}

def sha(b):return hashlib.sha256(b).hexdigest()
def write_verified(path,b,expected):
    if sha(b)!=expected:raise ValueError(f'Source hash mismatch: {path}')
    if path.exists() and path.read_bytes()!=b:raise ValueError(f'Refusing different existing file: {path}')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)

def restore_reference(old,payload):
    if sha(old)!='8ca161756182e59cafb505366025fbd1671ff24d7a8d3fe5d7bc374c01137282':raise ValueError('old champion reference mismatch')
    r=csv.DictReader(io.StringIO(old.decode()));rows=list(r)
    iron=json.loads(gzip.decompress(base64.b64decode(payload.strip(),validate=True)))
    if len(rows)!=322 or len(iron)!=322:raise ValueError('archive row count')
    stream=io.StringIO(newline='');w=csv.DictWriter(stream,fieldnames=r.fieldnames,lineterminator='\n');w.writeheader()
    for row,value in zip(rows,iron):row['pred_tap_iron']=value;w.writerow(row)
    result=stream.getvalue().encode()
    if sha(result)!='d6264a891299a8f846cd6e58e026b5ad44fa735f28d27b24391dcaafc25d8852':raise ValueError('exact V20Y CSV hash')
    out=io.BytesIO();info=zipfile.ZipInfo('result.csv',(2026,9,26,10,34,42))
    info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=2175008768
    with zipfile.ZipFile(out,'w') as z:z.writestr(info,result,compresslevel=6)
    if sha(out.getvalue())!='e20b9aa7fde0e1719cd7bdb27cf29492a362c1f4f413e52c7133831f5b5c3ee7':raise ValueError('exact V20Y ZIP hash')
    return result,out.getvalue()

def assemble(repo):
    repo=Path(repo).resolve();origin={}
    for name,expected in json.loads((ROOT/'CODE_SHA256.json').read_text()).items():
        if sha((ROOT/name).read_bytes())!=expected:raise ValueError(f'Code hash mismatch: {name}')
    def get(path):return subprocess.check_output(['git','show',f'{PIN}:{path}'],cwd=repo)
    for name,expected in HASHES.items():
        src=('work/parallel_rsi_v8_20260923/code/' if name.endswith('.py') else 'work/round2_v2_20260922_96.2534/data/')+name
        target=ROOT/name if name.endswith('.py') else ROOT/'data'/name
        write_verified(target,get(src),expected);origin[str(target.relative_to(ROOT))]={'commit':PIN,'path':src,'sha256':expected}
    old=get('work/v19a_iron_v18e_time_20260926/result.csv')
    result,archive=restore_reference(old,(ROOT/'reference_iron.json.gz.b64').read_bytes())
    write_verified(ROOT/'submission/result.csv',result,sha(result))
    write_verified(ROOT/'submission/submission.zip',archive,sha(archive))
    (ROOT/'audit').mkdir(exist_ok=True)
    (ROOT/'audit/SOURCE_ORIGINS.json').write_text(json.dumps(origin,indent=2)+'\n')
    print(json.dumps({'sources_verified':len(origin),'exact_csv_restored':sha(result),'exact_zip_restored':sha(archive),'model_inference_performed':False},indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo-root',type=Path,required=True);assemble(ap.parse_args().repo_root)
