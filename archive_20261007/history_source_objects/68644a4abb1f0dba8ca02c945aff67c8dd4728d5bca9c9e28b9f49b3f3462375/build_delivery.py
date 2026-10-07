"""Create a local engineering ZIP without frozen test prediction tables."""
from pathlib import Path
import hashlib,json,shutil,zipfile,sys,argparse
from runtime import ROOT,SEEDS,seal_models

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--final',action='store_true');parser.add_argument('--revision',type=int,default=1);args=parser.parse_args()
    seal_models(ROOT/'models')
    dst=ROOT/('delivery/T2_model_reproduction_verified' if args.final else 'delivery/T2_model_reproduction')
    if args.revision>1:dst=dst.with_name(dst.name+'_r'+str(args.revision))
    if dst.exists():raise FileExistsError('Delivery already exists; preserve previous snapshot')
    dst.mkdir(parents=True)
    for name in ['runtime.py','run.py','restore_expert.py','restore_upstream.py','restore_all_experts.py','README.md','requirements.txt','SOURCE_PROVENANCE.json','DATA_PROVENANCE.json']:
        shutil.copy2(ROOT/name,dst/name)
    shutil.copytree(ROOT/'source',dst/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(ROOT/'data',dst/'data')
    model_files=['v20y.joblib','mdv2_preprocessing_teacher.joblib','mdv2_net.pt','mdv2_bounds.json','upstream_expert_260927.pt','ARTIFACT_MANIFEST.json']+[f'expert_{s}.pt' for s in SEEDS]
    (dst/'models').mkdir()
    for name in model_files:shutil.copy2(ROOT/'models'/name,dst/'models'/name)
    (dst/'evidence').mkdir()
    evidence=['VERIFICATION.json','COLD_V20_VERIFICATION.json']
    if args.final:evidence+=['CLEAN_ROOM_VERIFICATION.json','COLD_FULL_PIPELINE_REPLAY.json','COLD_NETWORK_REPEAT.json']
    for name in evidence:
        shutil.copy2(ROOT/name,dst/'evidence'/name)
    # Model directory contains parameters only; no probe predictions or original
    # result CSV is shipped. Official inputs in data are legitimate input files.
    manifest={p.relative_to(dst).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in dst.rglob('*') if p.is_file()}
    (dst/'PACKAGE_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    target=ROOT/('T2_模型推理复现工程_20260930_已核验.zip' if args.final else 'T2_模型推理复现工程_20260930.zip')
    if args.revision>1:target=target.with_stem(target.stem+'_r'+str(args.revision))
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in dst.rglob('*'):
            if p.is_file():z.write(p,'T2_model_reproduction/'+p.relative_to(dst).as_posix())
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:raise ValueError('ZIP corruption')
        if any(x.endswith('.npz') or x.endswith('/result.csv') for x in z.namelist()):raise ValueError('Frozen outputs slipped into package')
    print(json.dumps({'engineering_zip':str(target),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'files':len(manifest)},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
