"""Reproduce the full model-selection experiment with no test labels."""
import argparse,json,os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import numpy as np
from features import build_features
from experiment import run
from select_ensemble import select

def main(data,output):
    out=Path(output).resolve();out.mkdir(exist_ok=True,parents=True)
    X,y,t,end,meta=build_features(data)
    np.savez_compressed(out/'features.npz',X=X,y=y,t=t,end=end)
    (out/'features.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    run(out,out/'dev',['2024-09','2024-10'],['cat_mae','cat_nohist','cat_recent','lgb_mae','lgb_rmse','mlp'])
    run(out,out/'dev_extra',['2024-09','2024-10'],['cat_compact','cat_rate','cat_residual'])
    selection=select(out,out/'reselected_config.json')
    run(out,out/'holdout',['2024-11'],list(selection['model_configs']))
    print('Completed. Inspect reselected_config.json and holdout/metrics.csv. Original selection.json was NOT changed.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',default='validation_reproduction');a=p.parse_args();main(a.data,a.out)
