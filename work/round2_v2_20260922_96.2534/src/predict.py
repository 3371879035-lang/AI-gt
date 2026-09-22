"""Offline V2 prediction from the three fresh full-data model bundles."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
from pathlib import Path
import argparse,json
import numpy as np,joblib
import addon
from models import derived_predictions,apply_blend
from v2io import load_v2,export
from learnerclean import FEATURES

def main():
    a=argparse.ArgumentParser();a.add_argument('--train-zip',required=True);a.add_argument('--test-zip',required=True);a.add_argument('--output',required=True)
    a.add_argument('--variant',choices=['blend','tree','pc','physics','separate'],default='blend');args=a.parse_args()
    root=Path(__file__).resolve().parents[1];tr,te,audit=load_v2(args.train_zip,args.test_zip)
    sel=json.loads((root/'docs'/'FINAL_FROZEN_SELECTION.json').read_text())
    x=te[FEATURES+['spout_no']];acc={}
    for seed in [42,137,271]:
      bundle=joblib.load(root/'models'/f'final_{seed}.joblib')
      if bundle['source_sha']!=audit['source_zip_sha256']:raise ValueError('Input ZIP hash differs from fitted V2 sources; audit/retrain, do not blindly reuse weights.')
      v=bundle['views'];A,info=v.all(x)
      pred={k:m.predict(x,v,A) for k,m in bundle['models'].items()};pred.update(derived_predictions(pred,info))
      for k,p in pred.items():acc.setdefault(k,[]).append(p)
    pp={k:np.mean(p,axis=0) for k,p in acc.items()}
    if args.variant=='blend':p=apply_blend(pp,sel['recipe'])
    elif args.variant=='separate':p=np.c_[pp[sel['best_per_target'][0]][:,0],pp[sel['best_per_target'][1]][:,1]]
    else:p=pp[sel['best_'+args.variant]]
    print(json.dumps(export(te.sample_id,p,args.output),indent=2))
if __name__=='__main__':main()
