"""CLI for trusted V20Y model, CPU only. Defaults are relative to this file."""
from pathlib import Path
import argparse,json,shutil
import v20y_model as m
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    sp=a.add_subparsers(dest='cmd',required=True)
    for cmd in ['train','predict']:
        p=sp.add_parser(cmd);p.add_argument('--data-dir',type=Path,default=ROOT/'data')
        p.add_argument('--model-dir',type=Path,default=ROOT/'models')
        if cmd=='predict':p.add_argument('--out-dir',type=Path,required=True)
    p=sp.add_parser('verify');p.add_argument('--generated',type=Path,required=True)
    p.add_argument('--reference',type=Path,default=ROOT/'submission/result.csv')
    p.add_argument('--output',type=Path)
    p=sp.add_parser('restore');p.add_argument('--out-dir',type=Path,required=True)
    args=a.parse_args()
    if args.cmd=='train':r=m.train(args.data_dir,args.model_dir)
    elif args.cmd=='predict':r=m.predict(args.data_dir,args.model_dir,args.out_dir)
    elif args.cmd=='verify':
        r=m.compare(m.read_rows(args.reference),m.read_rows(args.generated))
        r['generated_sha256']=m.digest(args.generated);r['reference_sha256']=m.digest(args.reference)
        r['byte_identical']=args.generated.read_bytes()==args.reference.read_bytes()
        if args.output:m.write_json(args.output,r)
    else:
        receipt=json.loads((ROOT/'OFFICIAL_SCORE.json').read_text())
        if m.digest(ROOT/'submission/submission.zip')!=receipt['submission_zip_sha256']:raise ValueError('archive hash')
        if m.digest(ROOT/'submission/result.csv')!=receipt['result_csv_sha256']:raise ValueError('csv hash')
        if args.out_dir.exists():raise FileExistsError(str(args.out_dir))
        shutil.copytree(ROOT/'submission',args.out_dir)
        r={'restored_exact_archive':True,'prediction_inference_performed':False}
    print(json.dumps(r,ensure_ascii=False,indent=2))
