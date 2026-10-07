"""CLI for trusted V20Y model, CPU only. Defaults are relative to this file."""
from pathlib import Path
import argparse,json
import v20y_model as m
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    sp=a.add_subparsers(dest='cmd',required=True)
    for cmd in ['train','predict']:
        p=sp.add_parser(cmd);p.add_argument('--data-dir',type=Path,default=ROOT/'data')
        p.add_argument('--model-dir',type=Path,default=ROOT/'models')
        if cmd=='predict':p.add_argument('--out-dir',type=Path,required=True)
    args=a.parse_args()
    if args.cmd=='train':r=m.train(args.data_dir,args.model_dir)
    elif args.cmd=='predict':r=m.predict(args.data_dir,args.model_dir,args.out_dir)
    print(json.dumps(r,ensure_ascii=False,indent=2))
